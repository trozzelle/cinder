#ifndef CINDER_VERSION_H
#define CINDER_VERSION_H

#define CINDER_API_VERSION_MAJOR 0
#define CINDER_API_VERSION_MINOR 1
#define CINDER_API_VERSION_PATCH 0

#ifndef CINDER_VERSION_STRING
#define CINDER_VERSION_STRING "0.1.0-dev"
#endif

#ifndef CINDER_BUILD_ID
#define CINDER_BUILD_ID "nogit"
#endif

#ifdef __cplusplus
extern "C" {
#endif

static inline const char *cinder_version_string(void)
{
	return CINDER_VERSION_STRING;
}

static inline const char *cinder_build_id_string(void)
{
	return CINDER_BUILD_ID;
}

#ifdef __cplusplus
}
#endif

#endif /* CINDER_VERSION_H */
