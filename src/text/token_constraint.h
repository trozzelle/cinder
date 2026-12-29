/*
 * Cinder Track C: engine/token_constraint.h
 *
 * Engine-facing per-request token constraint (structured outputs / forced tool
 * calls). The decode loop calls mask_logits() on the host logits row right before
 * sampling and accept_token() with the sampled token. Instances are owned per
 * request (never shared across slots) and only touched by the engine worker thread.
 *
 * Speculative decoding drafts several tokens before the target verifies them, so a
 * constraint can also be rolled back: save_checkpoint() before the draft advances it,
 * restore_checkpoint() when drafting is over, then the verified tokens are accepted
 * again one by one. ScopedConstraintCheckpoint pairs the two calls on every exit path.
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

	/*
	 * Remember the complete current state (one checkpoint at a time: a later save replaces
	 * it). Runs every speculative round, so implementations must not allocate once warm.
	 */
	virtual void save_checkpoint() = 0;

	/*
	 * Return to the saved state, undoing every accept_token() since. Consumes the
	 * checkpoint; without one it does nothing.
	 */
	virtual void restore_checkpoint() = 0;
};

/*
 * Saves a checkpoint on construction and restores it when the scope ends by any route (return, error
 * exit, exception), so a speculative window that fails half way never leaves the constraint advanced
 * over drafts nobody emitted. restore() rewinds early; the destructor then has nothing left to do.
 * A null constraint turns every call into a no-op.
 */
class ScopedConstraintCheckpoint {
public:
	explicit ScopedConstraintCheckpoint(TokenConstraint *constraint) : constraint_(constraint)
	{
		if (constraint_)
			constraint_->save_checkpoint();
	}
	~ScopedConstraintCheckpoint() { restore(); }

	ScopedConstraintCheckpoint(const ScopedConstraintCheckpoint &)            = delete;
	ScopedConstraintCheckpoint &operator=(const ScopedConstraintCheckpoint &) = delete;

	void restore()
	{
		if (constraint_) {
			constraint_->restore_checkpoint();
			constraint_ = nullptr;
		}
	}

private:
	TokenConstraint *constraint_;
};

} /* namespace cinder */

#endif /* CINDER_ENGINE_TOKEN_CONSTRAINT_H */
