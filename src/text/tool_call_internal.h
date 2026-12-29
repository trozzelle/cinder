/*
 * Cinder Tier 1E-1: engine/tool_call_internal.h
 *
 * Internal helpers shared between engine/tool_call.cpp (validation, format
 * resolution, streaming parsers) and engine/tool_call_grammar.cpp (forced-call
 * CFG compilation).
 */
#ifndef CINDER_ENGINE_TOOL_CALL_INTERNAL_H
#define CINDER_ENGINE_TOOL_CALL_INTERNAL_H

#include "text/tool_call.h"

#include <string>
#include <string_view>
#include <vector>

namespace cinder::tool_call_detail {

void             set_err(std::string *err, const std::string &msg);
bool             is_ws(char c);
std::string_view trim_view(std::string_view s);
bool             valid_tool_name(const std::string &n);
std::string      dumps_compact(const JsonValue &v);
bool             parse_ordered(std::string_view text, JsonValue &out);
const ToolFunction *find_tool(const std::vector<ToolFunction> *tools, const std::string &name);

int                      xml_resolve_schema(JsonSchemaCompiler &c, const JsonValue &schema,
					    const JsonValue *&out, std::string *err = nullptr);
std::vector<std::string> xml_schema_types(JsonSchemaCompiler &c, const JsonValue *schema);
bool                     xml_param_is_json_typed(JsonSchemaCompiler &c, const JsonValue *ps);
std::string              xml_literal(const JsonValue &v);
JsonValue                convert_xml_param(const std::string &raw, const JsonValue *schema,
					   JsonSchemaCompiler *c);

} /* namespace cinder::tool_call_detail */

#endif /* CINDER_ENGINE_TOOL_CALL_INTERNAL_H */
