// Small C++ helper library for vector distances.
// Python loads this through ctypes and uses it on the /distance endpoint to
// compare two embedding vectors. The search itself uses FAISS; this library is
// here to show the same math done in plain C++.

#include <cmath>

extern "C" {
    // Straight-line (L2) distance between two vectors of the given size.
    float euclidean_distance(const float* a, const float* b, int size) {
        float sum = 0.0f;
        for (int i = 0; i < size; ++i) {
            float diff = a[i] - b[i];
            sum += diff * diff;
        }
        return std::sqrt(sum);
    }

    // Cosine distance = 1 - cosine similarity. 0 means identical direction,
    // 1 means unrelated. Returns 1 if either vector is all zeros.
    float cosine_distance(const float* a, const float* b, int size) {
        float dot = 0.0f;
        float norm_a = 0.0f;
        float norm_b = 0.0f;
        for (int i = 0; i < size; ++i) {
            dot += a[i] * b[i];
            norm_a += a[i] * a[i];
            norm_b += b[i] * b[i];
        }
        if (norm_a == 0.0f || norm_b == 0.0f) return 1.0f;
        float similarity = dot / (std::sqrt(norm_a) * std::sqrt(norm_b));
        return 1.0f - similarity;
    }
}
