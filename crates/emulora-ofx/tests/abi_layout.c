/* Windows smoke test loading the Rust cdylib through the C SDK declarations.
 * Build and invocation instructions are in ../README.md.
 */
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
#include "emulora_ofx_mock.h"

typedef struct {
    EmuloraOfxRenderRequest request;
    int releases;
} Action;

static OfxStatus acquire_render(const void *instance, OfxPropertySetHandle input,
                                EmuloraOfxRenderRequest *request) {
    assert(instance && input && request);
    *request = ((Action *)input)->request;
    return kOfxStatOK;
}

static void release_render(const void *instance, OfxPropertySetHandle input) {
    assert(instance && input);
    ((Action *)input)->releases += 1;
}

static int abort_render(const void *instance, OfxPropertySetHandle input) {
    assert(instance && input);
    return 0;
}

static const void *fetch_suite(OfxPropertySetHandle host, const char *name, int version) {
    static const EmuloraOfxMockRenderSuiteV1 suite = {
        acquire_render, release_render, abort_render
    };
    return host && version == EMULORA_OFX_MOCK_VERSION &&
           strcmp(name, EMULORA_OFX_MOCK_SUITE) == 0 ? &suite : NULL;
}

int main(int argc, char **argv) {
    if (argc != 3) {
        fprintf(stderr, "usage: abi_layout <emulora_ofx.dll> <film data directory>\n");
        return 2;
    }
    HMODULE module = LoadLibraryA(argv[1]);
    assert(module);
    int (*count)(void) = (int (*)(void))GetProcAddress(module, "OfxGetNumberOfPlugins");
    OfxPlugin *(*get)(int) = (OfxPlugin *(*)(int))GetProcAddress(module, "OfxGetPlugin");
    EmuloraOfxCreateFn create = (EmuloraOfxCreateFn)GetProcAddress(module, "EmuloraOfxCreate");
    EmuloraOfxDestroyFn destroy = (EmuloraOfxDestroyFn)GetProcAddress(module, "EmuloraOfxDestroy");
    assert(count && get && create && destroy);
    assert(count() == 1 && get(1) == NULL);

    const OfxPlugin *plugin = get(0);
    assert(plugin && plugin->apiVersion == 1);
    assert(strcmp(plugin->pluginApi, "OfxImageEffectPluginAPI") == 0);
    assert(strcmp(plugin->pluginIdentifier, "org.emulora.film") == 0);
    OfxHost host = { (OfxPropertySetHandle)module, fetch_suite };
    plugin->setHost(&host);
    assert(plugin->mainEntry(kOfxActionLoad, NULL, NULL, NULL) == kOfxStatOK);

    void *instance = NULL;
    assert(create(argv[2], &instance) == kOfxStatOK);
    float in[5][32] = {0};
    float out[5][32] = {0};
    for (int y = 0; y < 5; ++y) {
        for (int x = 0; x < 7; ++x) {
            in[y][4*x] = 0.2f;
            in[y][4*x + 1] = 0.3f;
            in[y][4*x + 2] = 0.4f;
            in[y][4*x + 3] = 0.8f;
        }
    }
    EmuloraOfxRect bounds = { -3, 2, 4, 7 };
    EmuloraOfxRect window = { 0, 4, 4, 7 };
    Action action = {
        {
            { (uint8_t *)in, sizeof(in), 4 * sizeof(in[0]), bounds,
              -(int32_t)sizeof(in[0]), EmuloraOfxRgbaFloatLinear },
            { (uint8_t *)out, sizeof(out), 0, bounds,
              (int32_t)sizeof(out[0]), EmuloraOfxRgbaFloatLinear },
            bounds, window, -11, 12, EmuloraOfxStraight,
            { -12.25, 500, 0.0f, 0.01f, EmuloraOfxCorrelated, 4 }
        }, 0
    };
    assert(plugin->mainEntry("OfxImageEffectActionRender", instance,
                            (OfxPropertySetHandle)&action, NULL) == kOfxStatOK);
    assert(action.releases == 1);
    assert(isfinite(out[2][12]) && out[2][12] > 0.0f && out[2][15] == 0.8f);
    assert(out[2][11] == 0.0f && out[1][15] == 0.0f && out[2][28] == 0.0f);
    assert(destroy(instance) == kOfxStatOK);
    assert(plugin->mainEntry(kOfxActionUnload, NULL, NULL, NULL) == kOfxStatOK);
    FreeLibrary(module);
    puts("OpenFX 1.5.1 C descriptor and Emulora mock render ABI passed");
    return 0;
}
