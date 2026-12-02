#ifndef EMULORA_OFX_MOCK_H
#define EMULORA_OFX_MOCK_H

#include <ofxCore.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define EMULORA_OFX_MOCK_SUITE "org.emulora.MockRenderSuite"
#define EMULORA_OFX_MOCK_VERSION 1

enum {
    EmuloraOfxRgbaFloatLinear = 1,
    EmuloraOfxStraight = 0,
    EmuloraOfxPremultiplied = 1,
    EmuloraOfxFrozen = 0,
    EmuloraOfxIndependent = 1,
    EmuloraOfxCorrelated = 2
};

typedef struct {
    int32_t x1, y1, x2, y2;
} EmuloraOfxRect;

typedef struct {
    uint8_t *storage;
    size_t storage_bytes, first_pixel;
    EmuloraOfxRect bounds;
    int32_t row_bytes;
    int format;
} EmuloraOfxImageView;

typedef struct {
    double frame;
    uint64_t seed;
    float exposure_ev, grain_strength;
    int temporal_mode;
    uint32_t correlation_frames;
} EmuloraOfxKeyframe;

typedef struct {
    EmuloraOfxImageView source, output;
    EmuloraOfxRect source_domain, render_window;
    int64_t film_x, film_y;
    int alpha_mode;
    EmuloraOfxKeyframe keyframe;
} EmuloraOfxRenderRequest;

typedef struct {
    OfxStatus (*acquire_render)(const void *instance, OfxPropertySetHandle input,
                                EmuloraOfxRenderRequest *request);
    void (*release_render)(const void *instance, OfxPropertySetHandle input);
    int (*abort)(const void *instance, OfxPropertySetHandle input);
} EmuloraOfxMockRenderSuiteV1;

typedef OfxStatus (*EmuloraOfxCreateFn)(const char *data_dir, void **instance);
typedef OfxStatus (*EmuloraOfxDestroyFn)(void *instance);

#ifdef __cplusplus
}
#endif
#endif
