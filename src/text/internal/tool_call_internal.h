/*
 * Cinder Tier 1E-1: text/internal/tool_call_internal.h
 *
 * Internal helpers shared across text/tool_call (validation, format
 * resolution, streaming parsers) and text/tool_call_grammar.cpp (forced-call
 * CFG compilation).
 */
#ifndef CINDER_TEXT_INTERNAL_TOOL_CALL_INTERNAL_H
#define CINDER_TEXT_INTERNAL_TOOL_CALL_INTERNAL_H

#include "base/json.h"
#include "text/grammar.h"
#include "text/tool_call.h"

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

namespace cinder::tool_call_detail
{

void set_err(std::string *err, const std::string &msg);
bool is_ws(char c);
std::string_view trim_view(std::string_view s);
bool tool_name_char(char c);
bool valid_tool_name(const std::string &n);
std::string dumps_compact(const JsonValue &v);
bool parse_ordered(std::string_view text, JsonValue &out);
const ToolFunction *find_tool(const std::vector<ToolFunction> *tools, const std::string &name);
size_t partial_tag_suffix(std::string_view buf, std::string_view tag);
bool inside_json_string(const std::string &body, size_t pos);

int xml_resolve_schema(JsonSchemaCompiler &c, const JsonValue &schema, const JsonValue *&out,
                       std::string *err = nullptr);
std::vector<std::string> xml_schema_types(JsonSchemaCompiler &c, const JsonValue *schema);
bool xml_param_is_json_typed(JsonSchemaCompiler &c, const JsonValue *ps);
std::string xml_literal(const JsonValue &v);
JsonValue convert_xml_param(const std::string &raw, const JsonValue *schema, JsonSchemaCompiler *c);
size_t xml_tagged_value_end(std::string_view body, size_t vs, std::string_view close_tag,
                            bool json_typed, bool complete, bool *fallback);
bool parse_xml_attr(std::string_view tag_attrs, std::string_view attr_name, std::string &out);
bool gemma_inside_escape(const std::string &body, size_t pos);

} /* namespace cinder::tool_call_detail */

#endif /* CINDER_TEXT_INTERNAL_TOOL_CALL_INTERNAL_H */
