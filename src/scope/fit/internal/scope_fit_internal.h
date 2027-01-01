/*
 * Cinder Scope: scope/fit/internal/scope_fit_internal.h
 *
 * Internal helper declarations shared across split src/scope/fit/ translation
 * units. Never include from public headers.
 */
#ifndef CINDER_SCOPE_FIT_INTERNAL_H
#define CINDER_SCOPE_FIT_INTERNAL_H

#include "scope/scope_fit.h"
#include "text/grammar.h"

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <string>

namespace cinder::scope::fit_detail
{

void set_err(std::string *err, const std::string &msg);
uint64_t fnv1a_bytes(const void *data, size_t nbytes, uint64_t seed = 14695981039346656037ull);
uint64_t fnv1a_str(const std::string &s, uint64_t seed = 14695981039346656037ull);

std::shared_ptr<TokenConstraint> try_make_json_schema_constraint(const Tokenizer &tok,
                                                                 const std::string &schema_json);
bool is_degenerate_reply(const std::string &text);
int make_single_layer_steer_plan(const std::map<std::string, ScopeTensor> &vectors, uint32_t layer,
                                 float dose, uint32_t d_model, std::shared_ptr<ScopePlan> &plan_out,
                                 std::string *err);
std::string format_dose_key(float d);

} /* namespace cinder::scope::fit_detail */

#endif /* CINDER_SCOPE_FIT_INTERNAL_H */
