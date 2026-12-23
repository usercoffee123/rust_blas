#include <os/log.h>
#include <os/signpost.h>

static os_log_t fixture_log;

os_signpost_id_t blas_profile_begin(const char *fixture) {
    if (!fixture_log)
        fixture_log = os_log_create("org.blas-rust.profile", OS_LOG_CATEGORY_POINTS_OF_INTEREST);
    os_signpost_id_t id = os_signpost_id_generate(fixture_log);
    os_signpost_interval_begin(fixture_log, id, "BLAS fixture", "%{public}s", fixture);
    return id;
}

void blas_profile_end(os_signpost_id_t id) {
    os_signpost_interval_end(fixture_log, id, "BLAS fixture");
}
