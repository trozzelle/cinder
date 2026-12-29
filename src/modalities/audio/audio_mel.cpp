/*
 * Cinder: engine/audio_mel.cpp
 *
 * Pure C++20 deterministic OpenAI Whisper log-Mel spectrogram frontend:
 * Slaney Mel filterbank, periodic Hann window, reflect-padded STFT with
 * fast exact mixed-radix 400-point (16x25) FFT (generic DFT fallback),
 * and Whisper dynamic-range clamping + normalization.
 */
#include "modalities/audio/audio_mel.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <limits>
#include <vector>

namespace cinder
{
namespace
{

constexpr double kPi = 3.14159265358979323846;

int fail(std::string *err, const char *msg, int code = -EINVAL)
{
	if (err)
		*err = msg;
	return code;
}

/* Slaney Mel scale matching librosa (htk=False). */
double hz_to_mel_slaney(double hz)
{
	constexpr double f_sp = 200.0 / 3.0;
	constexpr double min_log_hz = 1000.0;
	constexpr double min_log_mel = min_log_hz / f_sp; /* 15.0 */
	const double logstep = std::log(6.4) / 27.0;
	if (hz < min_log_hz)
		return hz / f_sp;
	return min_log_mel + std::log(hz / min_log_hz) / logstep;
}

double mel_to_hz_slaney(double mel)
{
	constexpr double f_sp = 200.0 / 3.0;
	constexpr double min_log_hz = 1000.0;
	constexpr double min_log_mel = min_log_hz / f_sp; /* 15.0 */
	const double logstep = std::log(6.4) / 27.0;
	if (mel < min_log_mel)
		return mel * f_sp;
	return min_log_hz * std::exp(logstep * (mel - min_log_mel));
}

struct Cpx {
	float re = 0.0f;
	float im = 0.0f;
};

inline Cpx c_add(Cpx a, Cpx b)
{
	return {a.re + b.re, a.im + b.im};
}
inline Cpx c_sub(Cpx a, Cpx b)
{
	return {a.re - b.re, a.im - b.im};
}
inline Cpx c_mul(Cpx a, Cpx b)
{
	return {a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re};
}

/* In-place 16-point radix-2 DIF/DIT FFT (forward, exp(-2*pi*i*k*n/16)). */
void fft16(Cpx x[16], const Cpx tw16[8])
{
	/* Bit-reversal permutation for N=16 */
	static constexpr int kBitRev[16] = {0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15};
	Cpx t[16];
	for (int i = 0; i < 16; ++i)
		t[i] = x[kBitRev[i]];
	for (int i = 0; i < 16; ++i)
		x[i] = t[i];

	for (int len = 2; len <= 16; len <<= 1) {
		const int half = len >> 1;
		const int step = 16 / len;
		for (int i = 0; i < 16; i += len) {
			for (int j = 0; j < half; ++j) {
				const Cpx u = x[i + j];
				const Cpx v = c_mul(x[i + j + half], tw16[j * step]);
				x[i + j] = c_add(u, v);
				x[i + j + half] = c_sub(u, v);
			}
		}
	}
}

/* 5-point DFT (forward, exp(-2*pi*i*k*n/5)). */
inline void dft5(const Cpx in[5], Cpx out[5], const Cpx tw5[5][5])
{
	for (int k = 0; k < 5; ++k) {
		float re = in[0].re;
		float im = in[0].im;
		for (int n = 1; n < 5; ++n) {
			const Cpx w = tw5[k][n];
			re += in[n].re * w.re - in[n].im * w.im;
			im += in[n].re * w.im + in[n].im * w.re;
		}
		out[k] = {re, im};
	}
}

/* Precomputed twiddle tables for exact 400-point (16 x 25) Cooley-Tukey FFT. */
struct Fft400Plan {
	Cpx tw16[8];
	Cpx tw5[5][5];
	Cpx tw25[5][5];
	Cpx tw400[16][25];

	Fft400Plan()
	{
		for (int j = 0; j < 8; ++j) {
			const double a = -2.0 * kPi * j / 16.0;
			tw16[j] = {static_cast<float>(std::cos(a)),
			           static_cast<float>(std::sin(a))};
		}
		for (int k = 0; k < 5; ++k) {
			for (int n = 0; n < 5; ++n) {
				const double a5 = -2.0 * kPi * (k * n) / 5.0;
				tw5[k][n] = {static_cast<float>(std::cos(a5)),
				             static_cast<float>(std::sin(a5))};
				const double a25 = -2.0 * kPi * (k * n) / 25.0;
				tw25[k][n] = {static_cast<float>(std::cos(a25)),
				              static_cast<float>(std::sin(a25))};
			}
		}
		for (int k1 = 0; k1 < 16; ++k1) {
			for (int n2 = 0; n2 < 25; ++n2) {
				const double a = -2.0 * kPi * (k1 * n2) / 400.0;
				tw400[k1][n2] = {static_cast<float>(std::cos(a)),
				                 static_cast<float>(std::sin(a))};
			}
		}
	}

	/* Compute power spectrum |X[k]|^2 for k = 0..200 of a real 400-sample frame. */
	void real_power_400(const float frame[400], float out_power[201]) const
	{
		/* Step 1: 25 independent 16-point FFTs along n1 (stride 25). */
		Cpx stage[16][25];
		for (int n2 = 0; n2 < 25; ++n2) {
			Cpx col[16];
			for (int n1 = 0; n1 < 16; ++n1)
				col[n1] = {frame[25 * n1 + n2], 0.0f};
			fft16(col, tw16);
			for (int k1 = 0; k1 < 16; ++k1)
				stage[k1][n2] = c_mul(col[k1], tw400[k1][n2]);
		}

		/* Step 2: 16 independent 25-point (5x5) FFTs along n2; output index k = k1 + 16 * k2. */
		for (int k1 = 0; k1 < 16; ++k1) {
			Cpx sub[5][5];
			for (int m2 = 0; m2 < 5; ++m2) {
				Cpx in5[5];
				for (int m1 = 0; m1 < 5; ++m1)
					in5[m1] = stage[k1][5 * m1 + m2];
				Cpx out5[5];
				dft5(in5, out5, tw5);
				for (int j1 = 0; j1 < 5; ++j1)
					sub[j1][m2] = c_mul(out5[j1], tw25[j1][m2]);
			}
			for (int j1 = 0; j1 < 5; ++j1) {
				Cpx out5[5];
				dft5(sub[j1], out5, tw5);
				for (int j2 = 0; j2 < 5; ++j2) {
					const int k2 = j1 + 5 * j2;
					const int k = k1 + 16 * k2;
					if (k <= 200) {
						out_power[k] = out5[j2].re * out5[j2].re +
						               out5[j2].im * out5[j2].im;
					}
				}
			}
		}
	}
};

const Fft400Plan &get_fft400_plan()
{
	static const Fft400Plan plan;
	return plan;
}

inline bool is_pow2(uint32_t n)
{
	return n >= 2u && (n & (n - 1u)) == 0u;
}

/* In-place iterative radix-2 Cooley-Tukey FFT (forward, exp(-2*pi*i*k*n/N)). */
void fft_radix2_inplace(std::vector<Cpx> &x)
{
	const size_t n = x.size();
	for (size_t i = 1u, j = 0u; i < n; ++i) {
		size_t bit = n >> 1;
		for (; (j & bit) != 0u; bit >>= 1)
			j ^= bit;
		j ^= bit;
		if (i < j)
			std::swap(x[i], x[j]);
	}
	for (size_t len = 2u; len <= n; len <<= 1) {
		const size_t half = len >> 1;
		const double ang = -2.0 * kPi / static_cast<double>(len);
		const Cpx wlen = {static_cast<float>(std::cos(ang)),
		                  static_cast<float>(std::sin(ang))};
		for (size_t i = 0u; i < n; i += len) {
			Cpx w = {1.0f, 0.0f};
			for (size_t j = 0u; j < half; ++j) {
				const Cpx u = x[i + j];
				const Cpx v = c_mul(x[i + j + half], w);
				x[i + j] = c_add(u, v);
				x[i + j + half] = c_sub(u, v);
				w = c_mul(w, wlen);
			}
		}
	}
}

/* Precomputed bit-reversal and twiddle table for 512-point radix-2 FFT. */
struct Fft512Plan {
	uint16_t bitrev[512];
	Cpx tw[256];

	Fft512Plan()
	{
		for (uint32_t i = 0u; i < 512u; ++i) {
			uint32_t r = 0u;
			uint32_t x = i;
			for (int b = 0; b < 9; ++b) {
				r = (r << 1u) | (x & 1u);
				x >>= 1u;
			}
			bitrev[i] = static_cast<uint16_t>(r);
		}
		for (uint32_t j = 0u; j < 256u; ++j) {
			const double a = -2.0 * kPi * static_cast<double>(j) / 512.0;
			tw[j] = {static_cast<float>(std::cos(a)), static_cast<float>(std::sin(a))};
		}
	}

	void real_power_512(const float frame[512], float out_power[257]) const
	{
		Cpx x[512];
		for (uint32_t i = 0u; i < 512u; ++i)
			x[i] = {frame[bitrev[i]], 0.0f};
		for (uint32_t len = 2u; len <= 512u; len <<= 1u) {
			const uint32_t half = len >> 1u;
			const uint32_t step = 512u / len;
			for (uint32_t i = 0u; i < 512u; i += len) {
				for (uint32_t j = 0u; j < half; ++j) {
					const Cpx u = x[i + j];
					const Cpx v = c_mul(x[i + j + half], tw[j * step]);
					x[i + j] = c_add(u, v);
					x[i + j + half] = c_sub(u, v);
				}
			}
		}
		for (uint32_t k = 0u; k <= 256u; ++k)
			out_power[k] = x[k].re * x[k].re + x[k].im * x[k].im;
	}
};

const Fft512Plan &get_fft512_plan()
{
	static const Fft512Plan plan;
	return plan;
}

/* Generic power-of-2 radix-2 FFT power spectrum for non-512 n_fft. */
void real_power_radix2(const float *frame, uint32_t n_fft, float *out_power)
{
	std::vector<Cpx> x(n_fft);
	for (uint32_t i = 0u; i < n_fft; ++i)
		x[i] = {frame[i], 0.0f};
	fft_radix2_inplace(x);
	const uint32_t n_bins = n_fft / 2u + 1u;
	for (uint32_t k = 0u; k < n_bins; ++k)
		out_power[k] = x[k].re * x[k].re + x[k].im * x[k].im;
}

} /* namespace */

int audio_build_slaney_mel_filters_range(uint32_t n_fft, uint32_t n_mels, uint32_t sample_rate,
                                         double f_min_hz, double f_max_hz,
                                         std::vector<float> &out_filters, std::string *err)
{
	out_filters.clear();
	if (n_fft < 2u || n_fft > 16384u || (n_fft % 2u) != 0u)
		return fail(err, "n_fft must be an even integer in [2, 16384]");
	if (n_mels == 0u || n_mels > 512u)
		return fail(err, "n_mels must be in [1, 512]");
	if (sample_rate == 0u || sample_rate > 384000u)
		return fail(err, "sample_rate must be in [1, 384000]");
	if (!std::isfinite(f_min_hz) || !std::isfinite(f_max_hz) || f_min_hz < 0.0 ||
	    f_max_hz <= f_min_hz || f_max_hz > static_cast<double>(sample_rate) * 0.5 + 1e-3)
		return fail(err, "invalid mel frequency range [f_min, f_max]");

	const uint32_t n_bins = n_fft / 2u + 1u;
	out_filters.assign(static_cast<size_t>(n_mels) * n_bins, 0.0f);

	const double m_min = hz_to_mel_slaney(f_min_hz);
	const double m_max = hz_to_mel_slaney(f_max_hz);

	std::vector<double> f_pts(static_cast<size_t>(n_mels) + 2u, 0.0);
	for (uint32_t i = 0u; i < n_mels + 2u; ++i) {
		const double frac = static_cast<double>(i) / static_cast<double>(n_mels + 1u);
		f_pts[i] = mel_to_hz_slaney(m_min + frac * (m_max - m_min));
	}

	std::vector<double> fft_freqs(n_bins, 0.0);
	for (uint32_t k = 0u; k < n_bins; ++k)
		fft_freqs[k] = static_cast<double>(k) * static_cast<double>(sample_rate) /
		               static_cast<double>(n_fft);

	for (uint32_t m = 0u; m < n_mels; ++m) {
		const double f_left = f_pts[m];
		const double f_center = f_pts[m + 1u];
		const double f_right = f_pts[m + 2u];
		const double denom_l = f_center - f_left;
		const double denom_r = f_right - f_center;
		const double width = f_right - f_left;
		if (denom_l <= 0.0 || denom_r <= 0.0 || width <= 0.0)
			continue;
		const double enorm = 2.0 / width;
		float *row = &out_filters[static_cast<size_t>(m) * n_bins];
		for (uint32_t k = 0u; k < n_bins; ++k) {
			const double fk = fft_freqs[k];
			const double lower = (fk - f_left) / denom_l;
			const double upper = (f_right - fk) / denom_r;
			const double w = std::max(0.0, std::min(lower, upper)) * enorm;
			row[k] = static_cast<float>(w);
		}
	}
	return 0;
}

int audio_build_slaney_mel_filters(uint32_t n_fft, uint32_t n_mels, uint32_t sample_rate,
                                   std::vector<float> &out_filters, std::string *err)
{
	return audio_build_slaney_mel_filters_range(n_fft, n_mels, sample_rate, 0.0,
	                                            static_cast<double>(sample_rate) * 0.5,
	                                            out_filters, err);
}

int audio_compute_log_mel(const float *pcm, size_t n_samples, uint32_t sample_rate, uint32_t n_mels,
                          uint32_t n_fft, uint32_t hop_length, uint32_t target_frames,
                          std::vector<float> &out_mel, std::string *err)
{
	out_mel.clear();
	if (!pcm && n_samples > 0u)
		return fail(err, "null PCM buffer with non-zero length");
	if (hop_length == 0u || hop_length > 16384u)
		return fail(err, "hop_length must be in [1, 16384]");
	if (target_frames == 0u || target_frames > 32768u)
		return fail(err, "target_frames must be in [1, 32768]");

	std::vector<float> filters;
	const int frc = audio_build_slaney_mel_filters(n_fft, n_mels, sample_rate, filters, err);
	if (frc != 0)
		return frc;

	const uint64_t chunk_samples_u64 =
		static_cast<uint64_t>(target_frames) * static_cast<uint64_t>(hop_length);
	if (chunk_samples_u64 > 64ull * 1024ull * 1024ull)
		return fail(err, "mel window sample count exceeds limit");
	const size_t chunk_samples = static_cast<size_t>(chunk_samples_u64);
	const size_t pad = static_cast<size_t>(n_fft / 2u);
	const uint32_t n_bins = n_fft / 2u + 1u;

	/* Pad or trim input to exact chunk_samples, then center reflect-pad by n_fft / 2. */
	std::vector<float> padded(chunk_samples + 2u * pad, 0.0f);
	const size_t copy_n = std::min(n_samples, chunk_samples);
	for (size_t i = 0u; i < copy_n; ++i) {
		const float s = pcm[i];
		padded[pad + i] = std::isfinite(s) ? s : 0.0f;
	}
	if (chunk_samples == 1u) {
		for (size_t i = 0u; i < pad; ++i) {
			padded[pad - 1u - i] = padded[pad];
			padded[pad + 1u + i] = padded[pad];
		}
	} else if (chunk_samples >= 2u) {
		const size_t period = 2u * (chunk_samples - 1u);
		auto reflect_idx = [chunk_samples, period](size_t dist) -> size_t {
			const size_t m = dist % period;
			return (m < chunk_samples) ? m : (period - m);
		};
		for (size_t i = 0u; i < pad; ++i) {
			padded[pad - 1u - i] = padded[pad + reflect_idx(i + 1u)];
			padded[pad + chunk_samples + i] =
				padded[pad + reflect_idx(chunk_samples + i)];
		}
	}

	/* Periodic Hann window: 0.5 * (1 - cos(2*pi*n / n_fft)). */
	std::vector<float> hann(n_fft, 0.0f);
	for (uint32_t n = 0u; n < n_fft; ++n)
		hann[n] = static_cast<float>(
			0.5 * (1.0 - std::cos(2.0 * kPi * n / static_cast<double>(n_fft))));

	/* Optional generic DFT tables for non-400 n_fft (used only in unit tests / custom configs). */
	std::vector<float> gen_cos, gen_sin;
	const bool use_fast_400 = (n_fft == 400u);
	if (!use_fast_400) {
		gen_cos.resize(static_cast<size_t>(n_bins) * n_fft);
		gen_sin.resize(static_cast<size_t>(n_bins) * n_fft);
		for (uint32_t k = 0u; k < n_bins; ++k) {
			for (uint32_t n = 0u; n < n_fft; ++n) {
				const double a = -2.0 * kPi * static_cast<double>(k) *
				                 static_cast<double>(n) /
				                 static_cast<double>(n_fft);
				gen_cos[static_cast<size_t>(k) * n_fft + n] =
					static_cast<float>(std::cos(a));
				gen_sin[static_cast<size_t>(k) * n_fft + n] =
					static_cast<float>(std::sin(a));
			}
		}
	}

	out_mel.assign(static_cast<size_t>(n_mels) * target_frames, 0.0f);
	std::vector<float> frame_buf(n_fft, 0.0f);
	std::vector<float> power_buf(n_bins, 0.0f);
	const Fft400Plan *plan400 = use_fast_400 ? &get_fft400_plan() : nullptr;

	float global_max = -std::numeric_limits<float>::infinity();
	for (uint32_t t = 0u; t < target_frames; ++t) {
		const size_t base = static_cast<size_t>(t) * hop_length;
		for (uint32_t n = 0u; n < n_fft; ++n)
			frame_buf[n] = padded[base + n] * hann[n];

		if (use_fast_400) {
			plan400->real_power_400(frame_buf.data(), power_buf.data());
		} else {
			for (uint32_t k = 0u; k < n_bins; ++k) {
				const float *cr = &gen_cos[static_cast<size_t>(k) * n_fft];
				const float *sr = &gen_sin[static_cast<size_t>(k) * n_fft];
				float re = 0.0f, im = 0.0f;
				for (uint32_t n = 0u; n < n_fft; ++n) {
					re += frame_buf[n] * cr[n];
					im += frame_buf[n] * sr[n];
				}
				power_buf[k] = re * re + im * im;
			}
		}

		for (uint32_t m = 0u; m < n_mels; ++m) {
			const float *frow = &filters[static_cast<size_t>(m) * n_bins];
			float acc = 0.0f;
			for (uint32_t k = 0u; k < n_bins; ++k)
				acc += frow[k] * power_buf[k];
			const float lv = std::log10(std::max(acc, 1e-10f));
			out_mel[static_cast<size_t>(m) * target_frames + t] = lv;
			if (lv > global_max)
				global_max = lv;
		}
	}

	const float floor_val = global_max - 8.0f;
	for (float &v : out_mel) {
		if (v < floor_val)
			v = floor_val;
		v = (v + 4.0f) * 0.25f;
	}
	return 0;
}

int audio_compute_gemma4_mel(const float *pcm, size_t n_samples, uint32_t sample_rate,
                             uint32_t n_mels, uint32_t n_fft, uint32_t win_length,
                             uint32_t hop_length, float f_min_hz, float f_max_hz,
                             std::vector<float> &out_mel_tf, uint32_t &out_frames, std::string *err)
{
	out_mel_tf.clear();
	out_frames = 0u;
	if (!pcm || n_samples == 0u)
		return fail(err, "empty PCM buffer for Gemma 4 audio mel");
	if (n_fft < 2u || n_fft > 16384u || (n_fft % 2u) != 0u)
		return fail(err, "n_fft must be an even integer in [2, 16384]");
	if (n_mels == 0u || n_mels > 512u || sample_rate == 0u || sample_rate > 384000u)
		return fail(err, "invalid n_mels or sample_rate");
	if (win_length == 0u || win_length > n_fft || hop_length == 0u || hop_length > n_fft)
		return fail(err, "invalid win_length or hop_length");
	if (!std::isfinite(f_min_hz) || !std::isfinite(f_max_hz) || f_min_hz < 0.0f ||
	    f_max_hz <= f_min_hz || f_max_hz > static_cast<float>(sample_rate) * 0.5f + 1e-3f)
		return fail(err, "invalid [f_min_hz, f_max_hz] range");

	const uint32_t n_bins = n_fft / 2u + 1u;
	std::vector<float> filters(static_cast<size_t>(n_mels) * n_bins, 0.0f);
	const double m_min = hz_to_mel_slaney(static_cast<double>(f_min_hz));
	const double m_max = hz_to_mel_slaney(static_cast<double>(f_max_hz));
	std::vector<double> f_pts(static_cast<size_t>(n_mels) + 2u, 0.0);
	for (uint32_t i = 0u; i < n_mels + 2u; ++i) {
		const double frac = static_cast<double>(i) / static_cast<double>(n_mels + 1u);
		f_pts[i] = mel_to_hz_slaney(m_min + frac * (m_max - m_min));
	}
	std::vector<double> fft_freqs(n_bins, 0.0);
	for (uint32_t k = 0u; k < n_bins; ++k)
		fft_freqs[k] = static_cast<double>(k) * static_cast<double>(sample_rate) /
		               static_cast<double>(n_fft);
	for (uint32_t m = 0u; m < n_mels; ++m) {
		const double fl = f_pts[m], fc = f_pts[m + 1u], fr = f_pts[m + 2u];
		const double dl = fc - fl, dr = fr - fc, w = fr - fl;
		if (dl <= 0.0 || dr <= 0.0 || w <= 0.0)
			continue;
		const double enorm = 2.0 / w;
		float *row = &filters[static_cast<size_t>(m) * n_bins];
		for (uint32_t k = 0u; k < n_bins; ++k) {
			const double fk = fft_freqs[k];
			row[k] = static_cast<float>(
				std::max(0.0, std::min((fk - fl) / dl, (fr - fk) / dr)) * enorm);
		}
	}

	/* Unfold frames of length win_length with stride hop_length (zero-pad tail if < win_length). */
	const size_t n_frames_sz =
		(n_samples <= win_length) ? 1u : ((n_samples - win_length) / hop_length + 1u);
	if (n_frames_sz == 0u || n_frames_sz > 65536u)
		return fail(err, "Gemma 4 audio mel frame count out of bounds");
	out_frames = static_cast<uint32_t>(n_frames_sz);

	std::vector<float> hann(win_length, 0.0f);
	for (uint32_t n = 0u; n < win_length; ++n) {
		hann[n] = static_cast<float>(
			0.5 * (1.0 - std::cos(2.0 * kPi * (static_cast<double>(n) + 0.5) /
		                              static_cast<double>(win_length))));
	}

	const bool use_radix2 = is_pow2(n_fft);
	std::vector<Cpx> fft_buf(use_radix2 ? n_fft : 0u);
	std::vector<float> frame_buf(n_fft, 0.0f);
	std::vector<float> mag_buf(n_bins, 0.0f);
	out_mel_tf.assign(static_cast<size_t>(out_frames) * n_mels, 0.0f);

	for (uint32_t t = 0u; t < out_frames; ++t) {
		const size_t base = static_cast<size_t>(t) * hop_length;
		if (use_radix2) {
			for (uint32_t n = 0u; n < n_fft; ++n) {
				float s = 0.0f;
				if (n < win_length && base + n < n_samples) {
					const float raw = pcm[base + n];
					s = (std::isfinite(raw) ? raw : 0.0f) * hann[n];
				}
				fft_buf[n] = {s, 0.0f};
			}
			fft_radix2_inplace(fft_buf);
			for (uint32_t k = 0u; k < n_bins; ++k) {
				const float p = fft_buf[k].re * fft_buf[k].re +
				                fft_buf[k].im * fft_buf[k].im;
				mag_buf[k] = std::sqrt(p + 1e-10f);
			}
		} else {
			std::fill(frame_buf.begin(), frame_buf.end(), 0.0f);
			for (uint32_t n = 0u; n < win_length && base + n < n_samples; ++n) {
				const float raw = pcm[base + n];
				frame_buf[n] = (std::isfinite(raw) ? raw : 0.0f) * hann[n];
			}
			for (uint32_t k = 0u; k < n_bins; ++k) {
				float re = 0.0f, im = 0.0f;
				for (uint32_t n = 0u; n < n_fft; ++n) {
					const double a = -2.0 * kPi * static_cast<double>(k) *
					                 static_cast<double>(n) /
					                 static_cast<double>(n_fft);
					re += frame_buf[n] * static_cast<float>(std::cos(a));
					im += frame_buf[n] * static_cast<float>(std::sin(a));
				}
				mag_buf[k] = std::sqrt(re * re + im * im + 1e-10f);
			}
		}
		float *out_row = out_mel_tf.data() + static_cast<size_t>(t) * n_mels;
		for (uint32_t m = 0u; m < n_mels; ++m) {
			const float *frow = &filters[static_cast<size_t>(m) * n_bins];
			float acc = 0.0f;
			for (uint32_t k = 0u; k < n_bins; ++k)
				acc += frow[k] * mag_buf[k];
			out_row[m] = std::log(std::max(acc, 1e-3f));
		}
	}
	return 0;
}

int audio_compute_qwen3_spk_mel(const float *pcm, size_t n_samples, uint32_t sample_rate,
                                uint32_t n_mels, uint32_t n_fft, uint32_t hop_length,
                                uint32_t win_length, float f_min_hz, float f_max_hz,
                                std::vector<float> &out_mel, uint32_t &out_frames, std::string *err)
{
	out_mel.clear();
	out_frames = 0u;
	if (!pcm || n_samples == 0u)
		return fail(err, "empty PCM buffer for speaker mel spectrogram");
	if (hop_length == 0u || hop_length > n_fft)
		return fail(err, "hop_length must be in [1, n_fft]");
	if (win_length == 0u || win_length > n_fft)
		return fail(err, "win_length must be in [1, n_fft]");

	std::vector<float> filters;
	const int frc = audio_build_slaney_mel_filters_range(
		n_fft, n_mels, sample_rate, static_cast<double>(f_min_hz),
		static_cast<double>(f_max_hz), filters, err);
	if (frc != 0)
		return frc;

	const uint32_t n_bins = n_fft / 2u + 1u;
	const size_t pad = static_cast<size_t>((n_fft - hop_length) / 2u);
	const size_t min_len = std::max<size_t>(n_samples, 1u);
	const size_t padded_raw = min_len + 2u * pad;
	const size_t padded_len = std::max<size_t>(padded_raw, static_cast<size_t>(n_fft));
	const size_t n_frames_sz = (padded_len - static_cast<size_t>(n_fft)) / hop_length + 1u;
	if (n_frames_sz == 0u || n_frames_sz > 65536u)
		return fail(err, "speaker mel frame count out of bounds");
	out_frames = static_cast<uint32_t>(n_frames_sz);

	std::vector<float> padded(padded_len, 0.0f);
	for (size_t i = 0u; i < n_samples; ++i) {
		const float s = pcm[i];
		padded[pad + i] = std::isfinite(s) ? s : 0.0f;
	}
	if (n_samples == 1u) {
		for (size_t i = 0u; i < pad; ++i) {
			padded[pad - 1u - i] = padded[pad];
			padded[pad + 1u + i] = padded[pad];
		}
	} else {
		const size_t period = 2u * (n_samples - 1u);
		auto reflect_idx = [n_samples, period](size_t dist) -> size_t {
			const size_t m = dist % period;
			return (m < n_samples) ? m : (period - m);
		};
		for (size_t i = 0u; i < pad; ++i) {
			padded[pad - 1u - i] = padded[pad + reflect_idx(i + 1u)];
			padded[pad + n_samples + i] = padded[pad + reflect_idx(n_samples + i)];
		}
	}

	/* Periodic Hann window centered in n_fft. */
	std::vector<float> win(n_fft, 0.0f);
	const uint32_t win_off = (n_fft - win_length) / 2u;
	for (uint32_t n = 0u; n < win_length; ++n) {
		win[win_off + n] = static_cast<float>(
			0.5 * (1.0 - std::cos(2.0 * kPi * n / static_cast<double>(win_length))));
	}

	const bool use_radix2 = is_pow2(n_fft);
	std::vector<float> gen_cos, gen_sin;
	if (!use_radix2) {
		gen_cos.resize(static_cast<size_t>(n_bins) * n_fft);
		gen_sin.resize(static_cast<size_t>(n_bins) * n_fft);
		for (uint32_t k = 0u; k < n_bins; ++k) {
			for (uint32_t n = 0u; n < n_fft; ++n) {
				const double a = -2.0 * kPi * static_cast<double>(k) *
				                 static_cast<double>(n) /
				                 static_cast<double>(n_fft);
				gen_cos[static_cast<size_t>(k) * n_fft + n] =
					static_cast<float>(std::cos(a));
				gen_sin[static_cast<size_t>(k) * n_fft + n] =
					static_cast<float>(std::sin(a));
			}
		}
	}

	out_mel.assign(static_cast<size_t>(n_mels) * out_frames, 0.0f);
	std::vector<Cpx> fft_buf(use_radix2 ? n_fft : 0u);
	std::vector<float> frame_buf(n_fft, 0.0f);
	std::vector<float> mag_buf(n_bins, 0.0f);

	for (uint32_t t = 0u; t < out_frames; ++t) {
		const size_t base = static_cast<size_t>(t) * hop_length;
		if (use_radix2) {
			for (uint32_t n = 0u; n < n_fft; ++n)
				fft_buf[n] = {padded[base + n] * win[n], 0.0f};
			fft_radix2_inplace(fft_buf);
			for (uint32_t k = 0u; k < n_bins; ++k) {
				const float pwr = fft_buf[k].re * fft_buf[k].re +
				                  fft_buf[k].im * fft_buf[k].im;
				mag_buf[k] = std::sqrt(pwr + 1e-9f);
			}
		} else {
			for (uint32_t n = 0u; n < n_fft; ++n)
				frame_buf[n] = padded[base + n] * win[n];
			for (uint32_t k = 0u; k < n_bins; ++k) {
				const float *cr = &gen_cos[static_cast<size_t>(k) * n_fft];
				const float *sr = &gen_sin[static_cast<size_t>(k) * n_fft];
				float re = 0.0f;
				float im = 0.0f;
				for (uint32_t n = 0u; n < n_fft; ++n) {
					re += frame_buf[n] * cr[n];
					im += frame_buf[n] * sr[n];
				}
				mag_buf[k] = std::sqrt(re * re + im * im + 1e-9f);
			}
		}

		for (uint32_t m = 0u; m < n_mels; ++m) {
			const float *frow = &filters[static_cast<size_t>(m) * n_bins];
			float acc = 0.0f;
			for (uint32_t k = 0u; k < n_bins; ++k)
				acc += frow[k] * mag_buf[k];
			out_mel[static_cast<size_t>(m) * out_frames + t] =
				std::log(std::max(acc, 1e-5f));
		}
	}
	return 0;
}

int audio_compute_nemo_log_mel(const float *pcm, size_t n_samples, uint32_t sample_rate,
                               uint32_t n_mels, uint32_t n_fft, uint32_t win_length,
                               uint32_t hop_length, float preemph, float log_zero_guard_value,
                               bool normalize_per_feature, bool periodic_window,
                               std::vector<float> &out_mel, uint32_t &out_frames, std::string *err,
                               bool apply_log)
{
	out_mel.clear();
	out_frames = 0u;
	if (!pcm && n_samples > 0u)
		return fail(err, "null PCM buffer with non-zero length");
	if ((n_fft & (n_fft - 1u)) != 0u)
		return fail(err, "n_fft must be a power of 2 for radix-2 STFT");
	if (win_length == 0u || win_length > n_fft)
		return fail(err, "win_length must be in [1, n_fft]");
	if (hop_length == 0u || hop_length > 16384u)
		return fail(err, "hop_length must be in [1, 16384]");
	if (!std::isfinite(preemph) || preemph < 0.0f || preemph >= 1.0f)
		return fail(err, "preemph must be in [0.0, 1.0)");
	if (!std::isfinite(log_zero_guard_value) || log_zero_guard_value <= 0.0f)
		return fail(err, "log_zero_guard_value must be finite and > 0");

	std::vector<float> filters;
	const int frc = audio_build_slaney_mel_filters(n_fft, n_mels, sample_rate, filters, err);
	if (frc != 0)
		return frc;

	if (n_samples == 0u)
		return 0;

	const uint64_t frames_u64 = n_samples / static_cast<uint64_t>(hop_length) + 1ull;
	if (frames_u64 > 65536ull)
		return fail(err, "NeMo log-Mel frame count exceeds limit");
	out_frames = static_cast<uint32_t>(frames_u64);

	const size_t pad = static_cast<size_t>(n_fft / 2u);
	const uint32_t n_bins = n_fft / 2u + 1u;

	/* Center constant zero-padding + pre-emphasis (x[0], x[t] - preemph * x[t - 1]). */
	std::vector<float> padded(n_samples + 2u * pad, 0.0f);
	float prev = std::isfinite(pcm[0]) ? pcm[0] : 0.0f;
	padded[pad] = prev;
	for (size_t i = 1u; i < n_samples; ++i) {
		const float cur = std::isfinite(pcm[i]) ? pcm[i] : 0.0f;
		padded[pad + i] = cur - preemph * prev;
		prev = cur;
	}

	/* Hann window of win_length samples (periodic or symmetric). */
	std::vector<float> hann(win_length, 0.0f);
	if (win_length == 1u) {
		hann[0] = 1.0f;
	} else {
		const double denom = periodic_window ? static_cast<double>(win_length)
		                                     : static_cast<double>(win_length - 1u);
		for (uint32_t n = 0u; n < win_length; ++n) {
			hann[n] = static_cast<float>(
				0.5 * (1.0 - std::cos(2.0 * kPi * static_cast<double>(n) / denom)));
		}
	}

	const size_t win_off = static_cast<size_t>((n_fft - win_length) / 2u);
	out_mel.assign(static_cast<size_t>(n_mels) * out_frames, 0.0f);
	std::vector<float> frame_buf(n_fft, 0.0f);
	std::vector<float> power_buf(n_bins, 0.0f);
	const Fft512Plan *plan512 = (n_fft == 512u) ? &get_fft512_plan() : nullptr;

	for (uint32_t t = 0u; t < out_frames; ++t) {
		std::fill(frame_buf.begin(), frame_buf.end(), 0.0f);
		const size_t base = static_cast<size_t>(t) * hop_length + win_off;
		for (uint32_t n = 0u; n < win_length; ++n)
			frame_buf[win_off + n] = padded[base + n] * hann[n];

		if (plan512)
			plan512->real_power_512(frame_buf.data(), power_buf.data());
		else
			real_power_radix2(frame_buf.data(), n_fft, power_buf.data());

		for (uint32_t m = 0u; m < n_mels; ++m) {
			const float *frow = &filters[static_cast<size_t>(m) * n_bins];
			float acc = 0.0f;
			for (uint32_t k = 0u; k < n_bins; ++k)
				acc += frow[k] * power_buf[k];
			if (acc < 0.0f)
				acc = 0.0f;
			const float val = apply_log ? std::log(acc + log_zero_guard_value) : acc;
			out_mel[static_cast<size_t>(m) * out_frames + t] = val;
		}
	}

	if (normalize_per_feature) {
		for (uint32_t m = 0u; m < n_mels; ++m) {
			float *row = &out_mel[static_cast<size_t>(m) * out_frames];
			if (out_frames <= 1u) {
				row[0] = 0.0f;
				continue;
			}
			double mean = 0.0;
			for (uint32_t t = 0u; t < out_frames; ++t)
				mean += static_cast<double>(row[t]);
			mean /= static_cast<double>(out_frames);

			double sq_sum = 0.0;
			for (uint32_t t = 0u; t < out_frames; ++t) {
				const double diff = static_cast<double>(row[t]) - mean;
				sq_sum += diff * diff;
			}
			const double var = sq_sum / static_cast<double>(out_frames - 1u);
			const double inv_std = 1.0 / (std::sqrt(var) + 1e-5);
			for (uint32_t t = 0u; t < out_frames; ++t) {
				row[t] = static_cast<float>((static_cast<double>(row[t]) - mean) *
				                            inv_std);
			}
		}
	}
	return 0;
}

} /* namespace cinder */
