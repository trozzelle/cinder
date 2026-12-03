/*
 * Cinder Track C: engine/token_constraint.h
 *
 * Engine-facing per-request token constraint (structured outputs / forced tool
 * calls). The decode loop calls mask_logits() on the host logits row right before
 * sampling and accept_token() with the sampled token. Instances are owned per
 * request (never shared across slots) and only touched by the engine worker thread.
 */
#ifndef CINDER_ENGINE_TOKEN_CONSTRAINT_H
#define CINDER_ENGINE_TOKEN_CONSTRAINT_H

#include <cstdint>

namespace cinder {

class TokenConstraint {
public:
	virtual ~TokenConstraint() = default;

	/* Set logits of tokens that may not come next to -infinity (in place). */
	virtual void mask_logits(float *logits, uint32_t vocab_size) = 0;

	/* Advance the constraint with the sampled token; false if the token was rejected. */
	virtual bool accept_token(int32_t token_id) = 0;
};

} /* namespace cinder */

#endif /* CINDER_ENGINE_TOKEN_CONSTRAINT_H */
