#include "gguf_loader.h"
#include <cstdio>

int main() {
    const char * path = "incompatible-encoder.gguf";
    auto * ctx = ggml_init({4096, nullptr, true});
    auto * tensor = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
    ggml_set_name(tensor, "other.encoder.weight");
    auto * file = gguf_init_empty();
    gguf_add_tensor(file, tensor);
    bool written = gguf_write_to_file(file, path, true);
    gguf_free(file);
    ggml_free(ctx);
    if (!written) return 1;

    qwen3_asr::GGUFLoader loader;
    qwen3_asr::audio_encoder_model model;
    bool loaded = loader.load(path, model);
    std::remove(path);
    return loaded || loader.get_error().find("missing encoder convolution") == std::string::npos;
}
