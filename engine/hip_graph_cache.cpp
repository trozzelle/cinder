/*
 * Cinder: engine/hip_graph_cache.cpp
 *
 * HIP Graph decode capture cache; see hip_graph_cache.h for the contract.
 */
#include "hip_graph_cache.h"

#include <dlfcn.h>

#include <cstdlib>
#include <cstring>
#include <type_traits>

namespace cinder {

namespace {

bool env_flag_set(const char *name)
{
	const char *v = std::getenv(name);
	return v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0;
}

HipGraphApi load_graph_api_symbols(void *dl,
				   const char *s_begin,
				   const char *s_end,
				   const char *s_instantiate,
				   const char *s_launch,
				   const char *s_destroy,
				   const char *s_exec_destroy)
{
	HipGraphApi api;
	if (dl == nullptr)
		return api;

	bool ok  = true;
	auto sym = [&](auto &fn, const char *name) {
		fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(dlsym(dl, name));
		ok &= fn != nullptr;
	};
	sym(api.stream_begin_capture, s_begin);
	sym(api.stream_end_capture, s_end);
	sym(api.graph_instantiate, s_instantiate);
	sym(api.graph_launch, s_launch);
	sym(api.graph_destroy, s_destroy);
	sym(api.graph_exec_destroy, s_exec_destroy);
	return ok ? api : HipGraphApi{};
}

} /* namespace */

bool hip_graph_disabled_by_env()
{
	return env_flag_set(kHipGraphDisableEnv);
}

bool cuda_graph_disabled_by_env()
{
	return env_flag_set(kCudaGraphDisableEnv);
}

HipGraphApi load_hip_graph_api(void *dl)
{
	return load_graph_api_symbols(dl,
				      "hipStreamBeginCapture",
				      "hipStreamEndCapture",
				      "hipGraphInstantiate",
				      "hipGraphLaunch",
				      "hipGraphDestroy",
				      "hipGraphExecDestroy");
}

HipGraphApi load_cuda_graph_api(void *dl)
{
	return load_graph_api_symbols(dl,
				      "cinder_cuda_stream_begin_capture",
				      "cinder_cuda_stream_end_capture",
				      "cinder_cuda_graph_instantiate",
				      "cinder_cuda_graph_launch",
				      "cinder_cuda_graph_destroy",
				      "cinder_cuda_graph_exec_destroy");
}

HipGraphDecodeCache::~HipGraphDecodeCache()
{
	invalidate_all();
}

void HipGraphDecodeCache::init(const HipGraphApi &api)
{
	invalidate_all(); /* the executables belong to the previous API */
	api_ = api;
}

void HipGraphDecodeCache::invalidate_all()
{
	for (size_t i = 0u; i < count_; i++) {
		if (entries_[i].exec != nullptr && api_.graph_exec_destroy != nullptr)
			api_.graph_exec_destroy(entries_[i].exec);
		entries_[i] = Entry{};
	}
	count_  = 0u;
	broken_ = false;
}

HipGraphDecodeCache::Entry *HipGraphDecodeCache::find(const HipGraphKey &key)
{
	for (size_t i = 0u; i < count_; i++) {
		if (entries_[i].key == key)
			return &entries_[i];
	}
	return nullptr;
}

const HipGraphDecodeCache::Entry *HipGraphDecodeCache::find(const HipGraphKey &key) const
{
	for (size_t i = 0u; i < count_; i++) {
		if (entries_[i].key == key)
			return &entries_[i];
	}
	return nullptr;
}

bool HipGraphDecodeCache::contains(const HipGraphKey &key) const
{
	return find(key) != nullptr;
}

bool HipGraphDecodeCache::needs_capture(const HipGraphKey &key) const
{
	return api_.available() && !broken_ && find(key) == nullptr;
}

void HipGraphDecodeCache::destroy_entry(Entry &e)
{
	if (e.exec != nullptr && api_.graph_exec_destroy != nullptr)
		api_.graph_exec_destroy(e.exec);
	Entry &last = entries_[count_ - 1u];
	if (&e != &last)
		e = last;
	last = Entry{};
	count_--;
}

HipGraphDecodeCache::Entry &HipGraphDecodeCache::acquire_entry()
{
	if (count_ == kMaxEntries) {
		Entry *lru = &entries_[0];
		for (size_t i = 1u; i < count_; i++) {
			if (entries_[i].last_use < lru->last_use)
				lru = &entries_[i];
		}
		destroy_entry(*lru);
	}
	return entries_[count_++];
}

int HipGraphDecodeCache::run_or_capture(const HipGraphKey &key,
					void *stream,
					const std::function<int()> &record_fn,
					bool *used_graph,
					uint64_t *aux)
{
	if (used_graph)
		*used_graph = false;
	if (!api_.available() || stream == nullptr)
		return record_fn();

	if (Entry *hit = find(key)) {
		if (api_.graph_launch(hit->exec, stream) == 0) {
			hit->last_use = ++tick_;
			if (aux)
				*aux = hit->aux;
			if (used_graph)
				*used_graph = true;
			return 0;
		}
		/* A graph that no longer launches is dropped; the step still has to run. */
		destroy_entry(*hit);
		broken_ = true;
		return record_fn();
	}
	if (broken_)
		return record_fn();

	/* Record the step. Nothing enqueued while the stream captures executes. */
	if (api_.stream_begin_capture(stream, kHipStreamCaptureModeThreadLocal) != 0) {
		broken_ = true;
		return record_fn();
	}
	const int recorded = record_fn();
	void     *graph    = nullptr;
	const int ended    = api_.stream_end_capture(stream, &graph);
	if (recorded != 0 || ended != 0 || graph == nullptr) {
		if (graph != nullptr)
			api_.graph_destroy(graph);
		broken_ = true;
		return record_fn();
	}

	void     *exec = nullptr;
	const int inst = api_.graph_instantiate(&exec, graph, nullptr, nullptr, 0u);
	api_.graph_destroy(graph); /* the executable is independent of its source graph */
	if (inst != 0 || exec == nullptr) {
		if (exec != nullptr)
			api_.graph_exec_destroy(exec);
		broken_ = true;
		return record_fn();
	}

	Entry &e   = acquire_entry();
	e.key      = key;
	e.exec     = exec;
	e.last_use = ++tick_;
	e.aux      = aux ? *aux : 0u;
	if (api_.graph_launch(exec, stream) != 0) {
		destroy_entry(e);
		broken_ = true;
		return record_fn();
	}
	if (used_graph)
		*used_graph = true;
	return 0;
}

} /* namespace cinder */
