/*
 * Cinder: engine/kokoro_g2p.cpp
 *
 * Zero-Python Kokoro-82M text normalizer, embedded English lexicon + LTS rules,
 * [[...]] IPA passthrough, optional runtime dlopen of libespeak-ng.dylib, and
 * <= 510 phoneme-token chunker.
 */
#include "modalities/tts/kokoro/kokoro_g2p.h"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

namespace cinder
{
namespace
{

/* ---- Tier 2: Optional runtime dlopen of libespeak-ng.dylib ---- */

struct EspeakApi {
	void *handle = nullptr;
	int (*initialize)(int, int, const char *, int) = nullptr;
	int (*set_voice_by_name)(const char *) = nullptr;
	const char *(*text_to_phonemes)(const void **, int, int) = nullptr;
	bool ready = false;
	std::mutex mu;
};

EspeakApi &get_espeak_api()
{
	static EspeakApi api;
	static std::once_flag once;
	std::call_once(once, []() {
		static constexpr const char *kLibPaths[] = {
			"/opt/homebrew/lib/libespeak-ng.dylib",
			"/usr/local/lib/libespeak-ng.dylib",
		};
		for (const char *p : kLibPaths) {
			api.handle = ::dlopen(p, RTLD_LAZY | RTLD_LOCAL);
			if (api.handle)
				break;
		}
		if (!api.handle)
			return;
		api.initialize = reinterpret_cast<int (*)(int, int, const char *, int)>(
			::dlsym(api.handle, "espeak_Initialize"));
		api.set_voice_by_name = reinterpret_cast<int (*)(const char *)>(
			::dlsym(api.handle, "espeak_SetVoiceByName"));
		api.text_to_phonemes = reinterpret_cast<const char *(*)(const void **, int, int)>(
			::dlsym(api.handle, "espeak_TextToPhonemes"));
		if (!api.initialize || !api.set_voice_by_name || !api.text_to_phonemes) {
			::dlclose(api.handle);
			api.handle = nullptr;
			return;
		}
		/* AUDIO_OUTPUT_SYNCHRONOUS = 2 */
		if (api.initialize(2, 0, nullptr, 0) < 0) {
			::dlclose(api.handle);
			api.handle = nullptr;
			return;
		}
		api.ready = true;
	});
	return api;
}

std::string map_espeak_ipa_to_kokoro(std::string_view raw)
{
	std::string out;
	out.reserve(raw.size());
	for (size_t i = 0u; i < raw.size();) {
		/* Replace tʃ -> ʧ, dʒ -> ʤ, drop length mark ː */
		if (i + 3u <= raw.size() && raw[i] == 't' &&
		    static_cast<unsigned char>(raw[i + 1u]) == 0xca &&
		    static_cast<unsigned char>(raw[i + 2u]) == 0x83) {
			out += "\xca\xa7"; /* ʧ */
			i += 3u;
			continue;
		}
		if (i + 3u <= raw.size() && raw[i] == 'd' &&
		    static_cast<unsigned char>(raw[i + 1u]) == 0xca &&
		    static_cast<unsigned char>(raw[i + 2u]) == 0x92) {
			out += "\xca\xa4"; /* ʤ */
			i += 3u;
			continue;
		}
		/* Strip tie bar U+0361 (CC A1) */
		if (i + 1u < raw.size() && static_cast<unsigned char>(raw[i]) == 0xcc &&
		    static_cast<unsigned char>(raw[i + 1u]) == 0xa1) {
			i += 2u;
			continue;
		}
		out.push_back(raw[i]);
		++i;
	}
	return out;
}

/* Length of the punctuation mark at s[i] (0 when s[i] starts ordinary text). */
size_t punct_len_at(std::string_view s, size_t i)
{
	switch (s[i]) {
	case '.':
	case ',':
	case '!':
	case '?':
	case ';':
	case ':':
	case '"':
	case '(':
	case ')':
		return 1u;
	default:
		break;
	}
	if (i + 3u <= s.size() && static_cast<unsigned char>(s[i]) == 0xe2 &&
	    static_cast<unsigned char>(s[i + 1u]) == 0x80) {
		const unsigned char b2 = static_cast<unsigned char>(s[i + 2u]);
		/* — … “ ” */
		if (b2 == 0x94 || b2 == 0xa6 || b2 == 0x9c || b2 == 0x9d)
			return 3u;
	}
	return 0u;
}

/* Run eSpeak over one punctuation-free span; false when it yields no phonemes. */
bool espeak_span(EspeakApi &api, std::string_view span, std::string &out)
{
	std::string buf(span);
	const void *ptr = buf.c_str();
	std::string accum;
	while (ptr && *static_cast<const char *>(ptr) != '\0') {
		/* espeakCHARS_UTF8 = 1, espeakPHONEMES_IPA = 0x02 */
		const char *ph = api.text_to_phonemes(&ptr, 1, 0x02);
		if (!ph || !*ph)
			break;
		if (!accum.empty() && accum.back() != ' ')
			accum.push_back(' ');
		accum += map_espeak_ipa_to_kokoro(ph);
	}
	if (accum.empty())
		return false;
	out += accum;
	return true;
}

bool try_espeak_phonemes(std::string_view text, std::string_view lang, std::string &out)
{
	EspeakApi &api = get_espeak_api();
	if (!api.ready)
		return false;
	std::lock_guard<std::mutex> lk(api.mu);
	std::string lang_str(lang.empty() ? "en-us" : lang);
	if (api.set_voice_by_name(lang_str.c_str()) != 0) {
		if (api.set_voice_by_name("en-us") != 0)
			return false;
	}
	return KokoroG2P::phonemize_preserving_punct(
		text,
		[&api](std::string_view span, std::string &dst) {
			return espeak_span(api, span, dst);
		},
		out);
}

/* ---- Tier 1: Text Normalizer ---- */

std::string number_under_1000_to_words(uint64_t n)
{
	static constexpr const char *kOnes[] = {
		"zero",     "one",     "two",     "three",     "four",     "five",     "six",
		"seven",    "eight",   "nine",    "ten",       "eleven",   "twelve",   "thirteen",
		"fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen",
	};
	static constexpr const char *kTens[] = {
		"",      "",      "twenty",  "thirty", "forty",
		"fifty", "sixty", "seventy", "eighty", "ninety",
	};
	std::string out;
	if (n >= 100u) {
		out += kOnes[n / 100u];
		out += " hundred";
		n %= 100u;
		if (n > 0u)
			out.push_back(' ');
	}
	if (n >= 20u) {
		out += kTens[n / 10u];
		if ((n % 10u) > 0u) {
			out.push_back(' ');
			out += kOnes[n % 10u];
		}
	} else if (n > 0u || out.empty()) {
		out += kOnes[n];
	}
	return out;
}

std::string digits_spelled_out(std::string_view d)
{
	static constexpr const char *kDig[] = {
		"zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
	};
	std::string out;
	for (char c : d) {
		if (c >= '0' && c <= '9') {
			if (!out.empty())
				out.push_back(' ');
			out += kDig[c - '0'];
		}
	}
	return out;
}

std::string integer_to_words(uint64_t n)
{
	if (n == 0u)
		return "zero";
	/* Largest named scale is trillion (n < 1e15); beyond that spell digit by digit. */
	if (n >= 1000000000000000ull)
		return digits_spelled_out(std::to_string(n));
	struct Scale {
		uint64_t div;
		const char *name;
	};
	static constexpr Scale kScales[] = {
		{1000000000000ull, "trillion"},
		{1000000000ull, "billion"},
		{1000000ull, "million"},
		{1000ull, "thousand"},
	};
	std::string out;
	for (const Scale &sc : kScales) {
		if (n >= sc.div) {
			if (!out.empty())
				out.push_back(' ');
			out += number_under_1000_to_words(n / sc.div);
			out.push_back(' ');
			out += sc.name;
			n %= sc.div;
		}
	}
	if (n > 0u) {
		if (!out.empty())
			out.push_back(' ');
		out += number_under_1000_to_words(n);
	}
	return out;
}

/* Words for a decimal digit string of any length (no integer overflow). */
std::string digit_string_to_words(std::string_view digits)
{
	size_t nz = 0u;
	while (nz + 1u < digits.size() && digits[nz] == '0')
		++nz;
	digits.remove_prefix(nz);
	if (digits.size() > 15u)
		return digits_spelled_out(digits);
	return integer_to_words(std::strtoull(std::string(digits).c_str(), nullptr, 10));
}

std::string ordinal_to_words(std::string_view digits)
{
	std::string w = digit_string_to_words(digits);
	size_t sp = w.find_last_of(' ');
	std::string prefix = (sp == std::string::npos) ? "" : w.substr(0u, sp + 1u);
	std::string last = (sp == std::string::npos) ? w : w.substr(sp + 1u);

	if (last == "one")
		last = "first";
	else if (last == "two")
		last = "second";
	else if (last == "three")
		last = "third";
	else if (last == "five")
		last = "fifth";
	else if (last == "eight")
		last = "eighth";
	else if (last == "nine")
		last = "ninth";
	else if (last == "twelve")
		last = "twelfth";
	else if (!last.empty() && last.back() == 'y') {
		last.pop_back();
		last += "ieth";
	} else {
		last += "th";
	}
	return prefix + last;
}

std::string normalize_plain_text(std::string_view s)
{
	std::string out;
	out.reserve(s.size() + 32u);

	auto replace_unicode = [&](size_t &i) -> bool {
		const unsigned char b0 = static_cast<unsigned char>(s[i]);
		if (b0 == 0xe2 && i + 2u < s.size()) {
			const unsigned char b1 = static_cast<unsigned char>(s[i + 1u]);
			const unsigned char b2 = static_cast<unsigned char>(s[i + 2u]);
			if (b1 == 0x80 && (b2 == 0x98 || b2 == 0x99)) { /* ‘ ’ */
				out.push_back('\'');
				i += 3u;
				return true;
			}
			if (b1 == 0x80 && (b2 == 0x9c || b2 == 0x9d)) { /* “ ” */
				out.push_back('"');
				i += 3u;
				return true;
			}
			if (b1 == 0x80 && b2 == 0x93) { /* en-dash – */
				out += "\xe2\x80\x94";  /* — */
				i += 3u;
				return true;
			}
		}
		return false;
	};

	struct Abbrev {
		const char *pat;
		const char *rep;
	};
	static constexpr Abbrev kAbbrevs[] = {
		{"Mr.", "Mister"},     {"Mrs.", "Misses"},      {"Ms.", "Ms"},
		{"Dr.", "Doctor"},     {"St.", "Saint"},        {"Prof.", "Professor"},
		{"Jr.", "Junior"},     {"Sr.", "Senior"},       {"vs.", "versus"},
		{"etc.", "et cetera"}, {"e.g.", "for example"}, {"i.e.", "that is"},
	};

	for (size_t i = 0u; i < s.size();) {
		if (replace_unicode(i))
			continue;

		if (s.compare(i, 3u, "...") == 0) {
			out += "\xe2\x80\xa6"; /* … */
			i += 3u;
			continue;
		}
		if (s.compare(i, 2u, "--") == 0) {
			out += "\xe2\x80\x94"; /* — */
			i += 2u;
			continue;
		}

		/* Abbreviations at word boundary */
		if (std::isalpha(static_cast<unsigned char>(s[i])) &&
		    (i == 0u || !std::isalpha(static_cast<unsigned char>(s[i - 1u])))) {
			bool matched = false;
			for (const Abbrev &ab : kAbbrevs) {
				const size_t len = std::strlen(ab.pat);
				if (i + len <= s.size()) {
					bool eq = true;
					for (size_t j = 0u; j < len; ++j) {
						if (std::tolower(
							    static_cast<unsigned char>(s[i + j])) !=
						    std::tolower(static_cast<unsigned char>(
							    ab.pat[j]))) {
							eq = false;
							break;
						}
					}
					if (eq) {
						out += ab.rep;
						i += len;
						matched = true;
						break;
					}
				}
			}
			if (matched)
				continue;
		}

		/* Currency: $12.50 / $5 */
		if (s[i] == '$' && i + 1u < s.size() &&
		    std::isdigit(static_cast<unsigned char>(s[i + 1u]))) {
			size_t j = i + 1u;
			while (j < s.size() &&
			       (std::isdigit(static_cast<unsigned char>(s[j])) || s[j] == ','))
				++j;
			std::string int_digits;
			for (size_t k = i + 1u; k < j; ++k) {
				if (s[k] != ',')
					int_digits.push_back(s[k]);
			}
			out += digit_string_to_words(int_digits);
			out += (digit_string_to_words(int_digits) == "one") ? " dollar"
			                                                    : " dollars";
			if (j + 1u < s.size() && s[j] == '.' &&
			    std::isdigit(static_cast<unsigned char>(s[j + 1u]))) {
				size_t k = j + 1u;
				while (k < s.size() &&
				       std::isdigit(static_cast<unsigned char>(s[k])))
					++k;
				std::string frac(
					s.substr(j + 1u, std::min<size_t>(k - (j + 1u), 2u)));
				if (frac.size() == 1u)
					frac.push_back('0');
				uint64_t cents = std::strtoull(frac.c_str(), nullptr, 10);
				if (cents > 0u) {
					out += " and ";
					out += integer_to_words(cents);
					out += (cents == 1u) ? " cent" : " cents";
				}
				j = k;
			}
			i = j;
			continue;
		}

		/* Negative sign before number */
		if (s[i] == '-' && i + 1u < s.size() &&
		    std::isdigit(static_cast<unsigned char>(s[i + 1u])) &&
		    (i == 0u || std::isspace(static_cast<unsigned char>(s[i - 1u])))) {
			out += "minus ";
			++i;
			continue;
		}

		/* Numbers, decimals, ordinals, percentages */
		if (std::isdigit(static_cast<unsigned char>(s[i]))) {
			size_t j = i;
			while (j < s.size() &&
			       (std::isdigit(static_cast<unsigned char>(s[j])) || s[j] == ','))
				++j;
			std::string int_digits;
			for (size_t k = i; k < j; ++k) {
				if (s[k] != ',')
					int_digits.push_back(s[k]);
			}

			/* Check ordinal suffix: st/nd/rd/th */
			if (j + 2u <= s.size()) {
				const char c0 = static_cast<char>(
					std::tolower(static_cast<unsigned char>(s[j])));
				const char c1 = static_cast<char>(
					std::tolower(static_cast<unsigned char>(s[j + 1u])));
				const bool is_ord =
					((c0 == 's' && c1 == 't') || (c0 == 'n' && c1 == 'd') ||
				         (c0 == 'r' && c1 == 'd') || (c0 == 't' && c1 == 'h')) &&
					(j + 2u == s.size() ||
				         !std::isalnum(static_cast<unsigned char>(s[j + 2u])));
				if (is_ord) {
					out += ordinal_to_words(int_digits);
					i = j + 2u;
					continue;
				}
			}

			out += digit_string_to_words(int_digits);
			if (j + 1u < s.size() && s[j] == '.' &&
			    std::isdigit(static_cast<unsigned char>(s[j + 1u]))) {
				size_t k = j + 1u;
				while (k < s.size() &&
				       std::isdigit(static_cast<unsigned char>(s[k])))
					++k;
				out += " point ";
				out += digits_spelled_out(s.substr(j + 1u, k - (j + 1u)));
				j = k;
			}
			if (j < s.size() && s[j] == '%') {
				out += " percent";
				++j;
			}
			i = j;
			continue;
		}

		if (s[i] == '%') {
			out += " percent";
			++i;
			continue;
		}

		out.push_back(s[i]);
		++i;
	}
	return out;
}

/* ---- Embedded Compact English Lexicon (sorted by lowercase key) ---- */

struct LexEntry {
	const char *word;
	const char *ipa;
};

/* Sorted strictly lexicographically (ASCII strcmp order). */
static constexpr LexEntry kEngLexicon[] = {
	{"a", "ə"},
	{"about", "əbˈaʊt"},
	{"after", "ˈæftɚ"},
	{"again", "əɡˈɛn"},
	{"all", "ˈɔl"},
	{"always", "ˈɔlwˌeɪz"},
	{"am", "ˈæm"},
	{"an", "æn"},
	{"and", "ænd"},
	{"another", "ənˈʌðɚ"},
	{"any", "ˈɛni"},
	{"are", "ˈɑɹ"},
	{"as", "æz"},
	{"at", "æt"},
	{"audio", "ˈɔdiˌoʊ"},
	{"be", "bi"},
	{"because", "bɪkˈʌz"},
	{"been", "bɪn"},
	{"before", "bɪfˈɔɹ"},
	{"being", "bˈiɪŋ"},
	{"between", "bɪtwˈin"},
	{"billion", "bˈɪljən"},
	{"both", "bˈoʊθ"},
	{"but", "bʌt"},
	{"by", "baɪ"},
	{"can", "kæn"},
	{"cent", "sˈɛnt"},
	{"cents", "sˈɛnts"},
	{"cinder", "sˈɪndɚ"},
	{"come", "kˈʌm"},
	{"could", "kʊd"},
	{"day", "dˈeɪ"},
	{"did", "dˈɪd"},
	{"do", "dˈu"},
	{"doctor", "dˈɑktɚ"},
	{"does", "dˈʌz"},
	{"dollar", "dˈɑlɚ"},
	{"dollars", "dˈɑlɚz"},
	{"done", "dˈʌn"},
	{"down", "dˈaʊn"},
	{"each", "ˈiʧ"},
	{"eight", "ˈeɪt"},
	{"eighteen", "ˈeɪtˈin"},
	{"eighth", "ˈeɪtθ"},
	{"eighty", "ˈeɪti"},
	{"eleven", "ɪlˈɛvən"},
	{"english", "ˈɪŋɡlɪʃ"},
	{"even", "ˈivən"},
	{"every", "ˈɛvɹi"},
	{"example", "ɪɡzˈæmpəl"},
	{"fast", "fˈæst"},
	{"fifteen", "fˈɪftˈin"},
	{"fifth", "fˈɪfθ"},
	{"fifty", "fˈɪfti"},
	{"find", "fˈaɪnd"},
	{"first", "fˈɜɹst"},
	{"five", "fˈaɪv"},
	{"for", "fɔɹ"},
	{"forty", "fˈɔɹti"},
	{"four", "fˈɔɹ"},
	{"fourteen", "fˈɔɹtˈin"},
	{"fourth", "fˈɔɹθ"},
	{"from", "fɹʌm"},
	{"get", "ɡˈɛt"},
	{"give", "ɡˈɪv"},
	{"go", "ɡˈoʊ"},
	{"good", "ɡˈʊd"},
	{"great", "ɡɹˈeɪt"},
	{"had", "hæd"},
	{"has", "hæz"},
	{"have", "hæv"},
	{"he", "hi"},
	{"hello", "həlˈoʊ"},
	{"her", "hɜɹ"},
	{"here", "hˈɪɹ"},
	{"him", "hɪm"},
	{"his", "hɪz"},
	{"how", "hˈaʊ"},
	{"hundred", "hˈʌndɹəd"},
	{"i", "ˈaɪ"},
	{"if", "ɪf"},
	{"in", "ɪn"},
	{"into", "ˈɪntu"},
	{"is", "ɪz"},
	{"it", "ɪt"},
	{"its", "ɪts"},
	{"just", "ʤˈʌst"},
	{"know", "nˈoʊ"},
	{"kokoro", "kˈoʊkəɹoʊ"},
	{"language", "lˈæŋɡwɪʤ"},
	{"last", "lˈæst"},
	{"like", "lˈaɪk"},
	{"little", "lˈɪtəl"},
	{"local", "lˈoʊkəl"},
	{"long", "lˈɔŋ"},
	{"look", "lˈʊk"},
	{"made", "mˈeɪd"},
	{"make", "mˈeɪk"},
	{"many", "mˈɛni"},
	{"may", "mˈeɪ"},
	{"me", "mi"},
	{"million", "mˈɪljən"},
	{"minus", "mˈaɪnəs"},
	{"misses", "mˈɪsɪz"},
	{"mister", "mˈɪstɚ"},
	{"model", "mˈɑdəl"},
	{"more", "mˈɔɹ"},
	{"most", "mˈoʊst"},
	{"much", "mˈʌʧ"},
	{"must", "mʌst"},
	{"my", "maɪ"},
	{"name", "nˈeɪm"},
	{"new", "nˈu"},
	{"next", "nˈɛkst"},
	{"nine", "nˈaɪn"},
	{"nineteen", "nˈaɪntˈin"},
	{"ninety", "nˈaɪnti"},
	{"ninth", "nˈaɪnθ"},
	{"no", "nˈoʊ"},
	{"not", "nɑt"},
	{"now", "nˈaʊ"},
	{"number", "nˈʌmbɚ"},
	{"of", "ʌv"},
	{"off", "ˈɔf"},
	{"on", "ɔn"},
	{"one", "wˈʌn"},
	{"only", "ˈoʊnli"},
	{"or", "ɔɹ"},
	{"orpheus", "ˈɔɹfiəs"},
	{"other", "ˈʌðɚ"},
	{"our", "ˈaʊɚ"},
	{"out", "ˈaʊt"},
	{"over", "ˈoʊvɚ"},
	{"own", "ˈoʊn"},
	{"people", "pˈipəl"},
	{"percent", "pɚsˈɛnt"},
	{"point", "pˈɔɪnt"},
	{"professor", "pɹəfˈɛsɚ"},
	{"quick", "kwˈɪk"},
	{"read", "ɹˈid"},
	{"right", "ɹˈaɪt"},
	{"said", "sˈɛd"},
	{"saint", "sˈeɪnt"},
	{"same", "sˈeɪm"},
	{"say", "sˈeɪ"},
	{"second", "sˈɛkənd"},
	{"see", "sˈi"},
	{"seven", "sˈɛvən"},
	{"seventeen", "sˈɛvəntˈin"},
	{"seventh", "sˈɛvənθ"},
	{"seventy", "sˈɛvənti"},
	{"she", "ʃi"},
	{"should", "ʃʊd"},
	{"six", "sˈɪks"},
	{"sixteen", "sˈɪkstˈin"},
	{"sixth", "sˈɪksθ"},
	{"sixty", "sˈɪksti"},
	{"so", "sˈoʊ"},
	{"some", "sˈʌm"},
	{"speech", "spˈiʧ"},
	{"still", "stˈɪl"},
	{"such", "sˈʌʧ"},
	{"synthesis", "sˈɪnθəsɪs"},
	{"system", "sˈɪstəm"},
	{"take", "tˈeɪk"},
	{"ten", "tˈɛn"},
	{"test", "tˈɛst"},
	{"text", "tˈɛkst"},
	{"than", "ðæn"},
	{"that", "ðæt"},
	{"the", "ðə"},
	{"their", "ðɛɹ"},
	{"them", "ðɛm"},
	{"then", "ðɛn"},
	{"there", "ðɛɹ"},
	{"these", "ðˈiz"},
	{"they", "ðeɪ"},
	{"thing", "θˈɪŋ"},
	{"think", "θˈɪŋk"},
	{"third", "θˈɜɹd"},
	{"thirteen", "θˈɜɹtˈin"},
	{"thirty", "θˈɜɹti"},
	{"this", "ðɪs"},
	{"those", "ðˈoʊz"},
	{"thousand", "θˈaʊzənd"},
	{"three", "θɹˈi"},
	{"through", "θɹˈu"},
	{"time", "tˈaɪm"},
	{"to", "tu"},
	{"today", "tədˈeɪ"},
	{"too", "tˈu"},
	{"twelfth", "twˈɛlfθ"},
	{"twelve", "twˈɛlv"},
	{"twenty", "twˈɛnti"},
	{"two", "tˈu"},
	{"up", "ˈʌp"},
	{"us", "ʌs"},
	{"use", "jˈuz"},
	{"very", "vˈɛɹi"},
	{"voice", "vˈɔɪs"},
	{"want", "wˈɑnt"},
	{"was", "wʌz"},
	{"water", "wˈɔtɚ"},
	{"way", "wˈeɪ"},
	{"we", "wi"},
	{"well", "wˈɛl"},
	{"were", "wɜɹ"},
	{"what", "wˈʌt"},
	{"when", "wˈɛn"},
	{"where", "wˈɛɹ"},
	{"which", "wˈɪʧ"},
	{"while", "wˈaɪl"},
	{"who", "hˈu"},
	{"will", "wɪl"},
	{"with", "wɪð"},
	{"word", "wˈɜɹd"},
	{"words", "wˈɜɹdz"},
	{"work", "wˈɜɹk"},
	{"world", "wˈɜɹld"},
	{"would", "wʊd"},
	{"year", "jˈɪɹ"},
	{"you", "ju"},
	{"your", "jɔɹ"},
	{"zero", "zˈɪɹoʊ"},
};

const char *lookup_lexicon(std::string_view lower_word)
{
	constexpr size_t n = sizeof(kEngLexicon) / sizeof(kEngLexicon[0]);
	size_t lo = 0u;
	size_t hi = n;
	while (lo < hi) {
		const size_t mid = lo + (hi - lo) / 2u;
		const int cmp = lower_word.compare(kEngLexicon[mid].word);
		if (cmp == 0)
			return kEngLexicon[mid].ipa;
		if (cmp < 0)
			hi = mid;
		else
			lo = mid + 1u;
	}
	return nullptr;
}

bool is_vowel_ch(char c)
{
	return c == 'a' || c == 'e' || c == 'i' || c == 'o' || c == 'u' || c == 'y';
}

/* English Letter-To-Sound (LTS) rule fallback producing Kokoro-inventory IPA. */
std::string english_lts_word(std::string_view w)
{
	if (const char *hit = lookup_lexicon(w))
		return hit;

	std::string ipa;
	ipa.reserve(w.size() * 2u);
	const size_t n = w.size();
	bool placed_stress = false;
	auto emit_vowel = [&](const char *v) {
		if (!placed_stress) {
			ipa += "\xcb\x88"; /* ˈ */
			placed_stress = true;
		}
		ipa += v;
	};

	for (size_t i = 0u; i < n;) {
		auto rem = [&](const char *pat) -> bool {
			const size_t len = std::strlen(pat);
			return i + len <= n && w.compare(i, len, pat) == 0;
		};
		/* Suffixes & common clusters */
		if (i + 4u == n && rem("tion")) {
			ipa += "\xca\x83\xc9\x99n"; /* ʃən */
			i += 4u;
			continue;
		}
		if (i + 4u == n && rem("sion")) {
			ipa += "\xca\x92\xc9\x99n"; /* ʒən */
			i += 4u;
			continue;
		}
		if (rem("igh")) {
			emit_vowel("a\xc9\xaa"); /* aɪ */
			i += 3u;
			continue;
		}
		if (i == 0u && (rem("kn") || rem("gn") || rem("wr"))) {
			if (w[0] == 'w')
				ipa += "\xc9\xb9"; /* ɹ */
			else
				ipa.push_back('n');
			i += 2u;
			continue;
		}
		if (rem("ch")) {
			ipa += "\xca\xa7"; /* ʧ */
			i += 2u;
			continue;
		}
		if (rem("sh")) {
			ipa += "\xca\x83"; /* ʃ */
			i += 2u;
			continue;
		}
		if (rem("th")) {
			ipa += "\xce\xb8"; /* θ */
			i += 2u;
			continue;
		}
		if (rem("ph")) {
			ipa.push_back('f');
			i += 2u;
			continue;
		}
		if (rem("wh")) {
			ipa.push_back('w');
			i += 2u;
			continue;
		}
		if (rem("ng")) {
			ipa += "\xc5\x8b"; /* ŋ */
			i += 2u;
			continue;
		}
		if (rem("qu")) {
			ipa += "kw";
			i += 2u;
			continue;
		}
		if (rem("ck")) {
			ipa.push_back('k');
			i += 2u;
			continue;
		}
		if (rem("ee") || rem("ea")) {
			emit_vowel("i");
			i += 2u;
			continue;
		}
		if (rem("oo")) {
			emit_vowel("u");
			i += 2u;
			continue;
		}
		if (rem("ou") || rem("ow")) {
			emit_vowel("a\xca\x8a"); /* aʊ */
			i += 2u;
			continue;
		}
		if (rem("ai") || rem("ay")) {
			emit_vowel("e\xc9\xaa"); /* eɪ */
			i += 2u;
			continue;
		}
		if (rem("oi") || rem("oy")) {
			emit_vowel("\xc9\x94\xc9\xaa"); /* ɔɪ */
			i += 2u;
			continue;
		}
		if (rem("au") || rem("aw")) {
			emit_vowel("\xc9\x94"); /* ɔ */
			i += 2u;
			continue;
		}

		const char c = w[i];
		/* Silent trailing 'e' after consonant (magic-e handled below) */
		if (c == 'e' && i + 1u == n && n >= 3u && !is_vowel_ch(w[i - 1u]) &&
		    placed_stress) {
			++i;
			continue;
		}

		/* Doubled consonant */
		if (i + 1u < n && w[i + 1u] == c && !is_vowel_ch(c)) {
			++i;
			continue;
		}

		const bool magic_e =
			(i + 2u < n && !is_vowel_ch(w[i + 1u]) && w[i + 2u] == 'e' && i + 3u == n);
		if (c == 'a') {
			emit_vowel(magic_e ? "e\xc9\xaa" : "\xc3\xa6"); /* eɪ / æ */
		} else if (c == 'e') {
			emit_vowel(magic_e ? "i" : "\xc9\x9b"); /* i / ɛ */
		} else if (c == 'i') {
			emit_vowel(magic_e ? "a\xc9\xaa" : "\xc9\xaa"); /* aɪ / ɪ */
		} else if (c == 'o') {
			emit_vowel(magic_e ? "o\xca\x8a" : "\xc9\x91"); /* oʊ / ɑ */
		} else if (c == 'u') {
			emit_vowel(magic_e ? "u" : "\xca\x8c"); /* u / ʌ */
		} else if (c == 'y') {
			if (i == 0u)
				ipa.push_back('j');
			else if (i + 1u == n)
				emit_vowel("i");
			else
				emit_vowel("\xc9\xaa"); /* ɪ */
		} else if (c == 'c') {
			const bool soft = (i + 1u < n && (w[i + 1u] == 'e' || w[i + 1u] == 'i' ||
			                                  w[i + 1u] == 'y'));
			ipa.push_back(soft ? 's' : 'k');
		} else if (c == 'g') {
			const bool soft = (i + 1u < n && (w[i + 1u] == 'e' || w[i + 1u] == 'i' ||
			                                  w[i + 1u] == 'y'));
			if (soft)
				ipa += "\xca\xa4"; /* ʤ */
			else
				ipa += "\xc9\xa1"; /* ɡ */
		} else if (c == 'j') {
			ipa += "\xca\xa4"; /* ʤ */
		} else if (c == 'q') {
			ipa.push_back('k');
		} else if (c == 'r') {
			ipa += "\xc9\xb9"; /* ɹ */
		} else if (c == 'x') {
			ipa += "ks";
		} else if (c == '\'') {
			/* apostrophe inside contraction */
		} else {
			ipa.push_back(c);
		}
		++i;
	}
	return ipa;
}

std::string tier1_english_phonemes(std::string_view text)
{
	const std::string norm = KokoroG2P::normalize_text(text);
	std::string out;
	out.reserve(norm.size() * 2u);

	for (size_t i = 0u; i < norm.size();) {
		const unsigned char uc = static_cast<unsigned char>(norm[i]);
		if (std::isalpha(uc)) {
			size_t j = i;
			std::string lower;
			while (j < norm.size() &&
			       (std::isalpha(static_cast<unsigned char>(norm[j])) ||
			        norm[j] == '\'')) {
				lower.push_back(static_cast<char>(
					std::tolower(static_cast<unsigned char>(norm[j]))));
				++j;
			}
			out += english_lts_word(lower);
			i = j;
		} else {
			out.push_back(norm[i]);
			++i;
		}
	}
	return out;
}

size_t utf8_char_len(const char *p, size_t max_len)
{
	if (max_len == 0u)
		return 0u;
	const unsigned char c = static_cast<unsigned char>(p[0]);
	if (c < 0x80u)
		return 1u;
	if ((c & 0xe0u) == 0xc0u && max_len >= 2u)
		return 2u;
	if ((c & 0xf0u) == 0xe0u && max_len >= 3u)
		return 3u;
	if ((c & 0xf8u) == 0xf0u && max_len >= 4u)
		return 4u;
	return 1u;
}

bool is_break_punct(std::string_view sym)
{
	return sym == "!" || sym == "." || sym == "?" || sym == "\xe2\x80\xa6" || sym == ";" ||
	       sym == ":" || sym == "," || sym == "\xe2\x80\x94" || sym == " ";
}

int break_priority(std::string_view sym)
{
	if (sym == "!" || sym == "." || sym == "?" || sym == "\xe2\x80\xa6")
		return 3;
	if (sym == ";" || sym == ":" || sym == "," || sym == "\xe2\x80\x94")
		return 2;
	if (sym == " ")
		return 1;
	return 0;
}

} /* namespace */

std::string KokoroG2P::normalize_text(std::string_view text)
{
	/* Preserve [[...]] IPA blocks verbatim while normalizing surrounding prose. */
	std::string out;
	out.reserve(text.size() + 32u);
	size_t pos = 0u;
	while (pos < text.size()) {
		const size_t open = text.find("[[", pos);
		if (open == std::string_view::npos) {
			out += normalize_plain_text(text.substr(pos));
			break;
		}
		if (open > pos)
			out += normalize_plain_text(text.substr(pos, open - pos));
		const size_t close = text.find("]]", open + 2u);
		if (close == std::string_view::npos) {
			out += normalize_plain_text(text.substr(open));
			break;
		}
		out.append(text.substr(open, close + 2u - open));
		pos = close + 2u;
	}
	return out;
}

std::string KokoroG2P::map_espeak_ipa(std::string_view raw)
{
	return map_espeak_ipa_to_kokoro(raw);
}

bool KokoroG2P::is_espeak_available()
{
	return get_espeak_api().ready;
}

std::string KokoroG2P::text_to_phonemes(std::string_view text, std::string_view lang,
                                        bool allow_espeak)
{
	std::string out;
	out.reserve(text.size() * 2u);

	auto convert_segment = [&](std::string_view seg) {
		if (seg.empty())
			return;
		if (allow_espeak) {
			const std::string norm = normalize_plain_text(seg);
			std::string ep;
			if (try_espeak_phonemes(norm, lang, ep)) {
				out += ep;
				return;
			}
		}
		out += tier1_english_phonemes(seg);
	};

	size_t pos = 0u;
	while (pos < text.size()) {
		const size_t open = text.find("[[", pos);
		if (open == std::string_view::npos) {
			convert_segment(text.substr(pos));
			break;
		}
		if (open > pos)
			convert_segment(text.substr(pos, open - pos));
		const size_t close = text.find("]]", open + 2u);
		if (close == std::string_view::npos) {
			convert_segment(text.substr(open));
			break;
		}
		out.append(text.substr(open + 2u, close - (open + 2u)));
		pos = close + 2u;
	}
	return out;
}

std::vector<int32_t>
KokoroG2P::phonemes_to_ids(const std::unordered_map<std::string, int32_t> &vocab,
                           std::string_view phonemes)
{
	std::vector<int32_t> ids;
	ids.reserve(phonemes.size());
	for (size_t i = 0u; i < phonemes.size();) {
		const size_t clen = utf8_char_len(phonemes.data() + i, phonemes.size() - i);
		std::string sym(phonemes.substr(i, clen));
		auto it = vocab.find(sym);
		if (it != vocab.end() && it->second > 0) {
			ids.push_back(it->second);
		} else if (sym == "\n" || sym == "\t") {
			auto sit = vocab.find(" ");
			if (sit != vocab.end() && sit->second > 0)
				ids.push_back(sit->second);
		}
		i += clen;
	}
	return ids;
}

std::vector<KokoroPhonemeChunk>
KokoroG2P::chunk_phonemes(const std::unordered_map<std::string, int32_t> &vocab,
                          std::string_view phonemes, uint32_t max_tokens)
{
	const uint32_t cap = std::clamp<uint32_t>(max_tokens, 1u, kKokoroMaxPhonemeTokens);

	struct TokSym {
		std::string sym;
		int32_t id;
	};
	std::vector<TokSym> syms;
	syms.reserve(phonemes.size());
	for (size_t i = 0u; i < phonemes.size();) {
		const size_t clen = utf8_char_len(phonemes.data() + i, phonemes.size() - i);
		std::string sym(phonemes.substr(i, clen));
		if (sym == "\n" || sym == "\t")
			sym = " ";
		auto it = vocab.find(sym);
		if (it != vocab.end() && it->second > 0)
			syms.push_back({std::move(sym), it->second});
		i += clen;
	}

	std::vector<KokoroPhonemeChunk> chunks;
	size_t start = 0u;
	while (start < syms.size()) {
		const size_t rem = syms.size() - start;
		size_t end = start + std::min<size_t>(rem, cap);
		if (rem > cap) {
			size_t best_split = 0u;
			int best_prio = 0;
			for (size_t j = end; j > start; --j) {
				if (is_break_punct(syms[j - 1u].sym)) {
					const int pr = break_priority(syms[j - 1u].sym);
					if (pr > best_prio) {
						best_prio = pr;
						best_split = j;
						if (pr == 3)
							break;
					}
				}
			}
			if (best_split > start)
				end = best_split;
		}

		KokoroPhonemeChunk c;
		c.phoneme_ids.reserve(end - start);
		c.input_ids.reserve(end - start + 2u);
		c.input_ids.push_back(0);
		for (size_t j = start; j < end; ++j) {
			c.phonemes += syms[j].sym;
			c.phoneme_ids.push_back(syms[j].id);
			c.input_ids.push_back(syms[j].id);
		}
		c.input_ids.push_back(0);
		chunks.push_back(std::move(c));
		start = end;
	}
	return chunks;
}

std::vector<KokoroPhonemeChunk> KokoroG2P::process(const KokoroConfig &cfg, std::string_view text,
                                                   std::string_view lang, bool allow_espeak)
{
	const std::string phonemes = text_to_phonemes(text, lang, allow_espeak);
	return chunk_phonemes(cfg.vocab, phonemes, kKokoroMaxPhonemeTokens);
}

bool KokoroG2P::phonemize_preserving_punct(
	std::string_view text,
	const std::function<bool(std::string_view, std::string &)> &phonemize_span,
	std::string &out)
{
	std::string accum;
	bool any_words = false;
	size_t i = 0u;
	while (i < text.size()) {
		if (const size_t pl = punct_len_at(text, i); pl > 0u) {
			accum.append(text.substr(i, pl));
			i += pl;
			continue;
		}
		if (std::isspace(static_cast<unsigned char>(text[i]))) {
			if (!accum.empty() && accum.back() != ' ')
				accum.push_back(' ');
			++i;
			continue;
		}
		size_t j = i;
		while (j < text.size() && punct_len_at(text, j) == 0u)
			++j;
		size_t e = j;
		while (e > i && std::isspace(static_cast<unsigned char>(text[e - 1u])))
			--e;
		if (phonemize_span(text.substr(i, e - i), accum))
			any_words = true;
		i = e;
	}
	if (!any_words)
		return false;
	out = std::move(accum);
	return true;
}

} /* namespace cinder */
