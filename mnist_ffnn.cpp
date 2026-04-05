#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

// =============================
// MNIST download + load
// =============================

int read_be_int(std::ifstream& f) {
    unsigned char b[4];
    f.read(reinterpret_cast<char*>(b), 4);
    return (int(b[0]) << 24) | (int(b[1]) << 16) | (int(b[2]) << 8) | int(b[3]);
}

void run_cmd(const std::string& cmd) {
    int code = std::system(cmd.c_str());
    if (code != 0) {
        throw std::runtime_error("Command failed: " + cmd);
    }
}

void download_mnist(const std::string& dir) {
    fs::create_directories(dir);

    const std::vector<std::string> files = {
        "train-images-idx3-ubyte.gz",
        "train-labels-idx1-ubyte.gz",
        "t10k-images-idx3-ubyte.gz",
        "t10k-labels-idx1-ubyte.gz"
    };

    const std::vector<std::string> mirrors = {
        "http://yann.lecun.com/exdb/mnist/",
        "https://ossci-datasets.s3.amazonaws.com/mnist/"
    };

    for (const auto& gz_name : files) {
        std::string raw_name = gz_name.substr(0, gz_name.size() - 3); // remove ".gz"
        fs::path raw_path = fs::path(dir) / raw_name;
        fs::path gz_path  = fs::path(dir) / gz_name;

        if (fs::exists(raw_path)) continue;

        if (!fs::exists(gz_path)) {
            bool ok = false;
            for (const auto& mirror : mirrors) {
                std::string cmd = "curl -L --fail -o \"" + gz_path.string() + "\" \"" + mirror + gz_name + "\"";
                if (std::system(cmd.c_str()) == 0) {
                    ok = true;
                    break;
                }
            }
            if (!ok) {
                throw std::runtime_error("Could not download: " + gz_name);
            }
        }

        run_cmd("gzip -df \"" + gz_path.string() + "\"");
    }
}

struct Dataset {
    int n = 0;
    int rows = 0;
    int cols = 0;
    std::vector<float> x;          // flattened: n * (rows*cols)
    std::vector<unsigned char> y;  // labels
};

Dataset load_mnist(const std::string& image_file,
                   const std::string& label_file,
                   size_t limit = 0) {
    std::ifstream img(image_file, std::ios::binary);
    std::ifstream lab(label_file, std::ios::binary);

    if (!img) throw std::runtime_error("Cannot open image file: " + image_file);
    if (!lab) throw std::runtime_error("Cannot open label file: " + label_file);

    int img_magic = read_be_int(img);
    int num_images = read_be_int(img);
    int rows = read_be_int(img);
    int cols = read_be_int(img);

    int lab_magic = read_be_int(lab);
    int num_labels = read_be_int(lab);

    if (img_magic != 2051) throw std::runtime_error("Bad MNIST image file.");
    if (lab_magic != 2049) throw std::runtime_error("Bad MNIST label file.");

    int n = std::min(num_images, num_labels);
    if (limit > 0 && static_cast<size_t>(n) > limit) {
        n = static_cast<int>(limit);
    }

    Dataset ds;
    ds.n = n;
    ds.rows = rows;
    ds.cols = cols;
    int D = rows * cols;

    ds.x.resize(static_cast<size_t>(n) * D);
    ds.y.resize(n);

    std::vector<unsigned char> buffer(D);

    for (int i = 0; i < n; ++i) {
        img.read(reinterpret_cast<char*>(buffer.data()), D);
        for (int j = 0; j < D; ++j) {
            ds.x[static_cast<size_t>(i) * D + j] = buffer[j] / 255.0f;
        }
    }

    lab.read(reinterpret_cast<char*>(ds.y.data()), n);

    return ds;
}

// =============================
// Tiny neural net from scratch
// 784 -> hidden -> 10
// =============================

enum class Activation {
    RELU,
    SELU,
    SIGMOID,
    TANH
};

std::string act_name(Activation a) {
    switch (a) {
        case Activation::RELU:    return "relu";
        case Activation::SELU:    return "selu";
        case Activation::SIGMOID: return "sigmoid";
        case Activation::TANH:    return "tanh";
    }
    return "unknown";
}

float activate(float z, Activation a) {
    switch (a) {
        case Activation::RELU:
            return z > 0.0f ? z : 0.0f;
        case Activation::SELU: {
            const float alpha = 1.6732632423543772f;
            const float scale = 1.0507009873554805f;
            return z > 0.0f ? scale * z : scale * alpha * (std::exp(z) - 1.0f);
        }
        case Activation::SIGMOID:
            return 1.0f / (1.0f + std::exp(-z));
        case Activation::TANH:
            return std::tanh(z);
    }
    return z;
}

float activate_derivative_from_z(float z, Activation a) {
    switch (a) {
        case Activation::RELU:
            return z > 0.0f ? 1.0f : 0.0f;
        case Activation::SELU: {
            const float alpha = 1.6732632423543772f;
            const float scale = 1.0507009873554805f;
            return z > 0.0f ? scale : scale * alpha * std::exp(z);
        }
        case Activation::SIGMOID: {
            float s = 1.0f / (1.0f + std::exp(-z));
            return s * (1.0f - s);
        }
        case Activation::TANH: {
            float t = std::tanh(z);
            return 1.0f - t * t;
        }
    }
    return 1.0f;
}

float init_std(int fan_in, Activation a) {
    switch (a) {
        case Activation::RELU:
            return std::sqrt(2.0f / fan_in);  // He-like
        case Activation::SELU:
            return std::sqrt(1.0f / fan_in);  // LeCun-like
        case Activation::SIGMOID:
        case Activation::TANH:
            return std::sqrt(1.0f / fan_in);  // Xavier-ish
    }
    return 0.05f;
}

struct Net {
    int in_dim;
    int hidden_dim;
    int out_dim;
    Activation act;

    std::vector<float> W1; // [hidden, in]
    std::vector<float> b1; // [hidden]
    std::vector<float> W2; // [out, hidden]
    std::vector<float> b2; // [out]

    std::mt19937 rng;

    Net(int in_dim_, int hidden_dim_, int out_dim_, Activation act_, unsigned seed = 42)
        : in_dim(in_dim_), hidden_dim(hidden_dim_), out_dim(out_dim_), act(act_), rng(seed) {
        W1.resize(static_cast<size_t>(hidden_dim) * in_dim);
        b1.assign(hidden_dim, 0.0f);
        W2.resize(static_cast<size_t>(out_dim) * hidden_dim);
        b2.assign(out_dim, 0.0f);

        std::normal_distribution<float> d1(0.0f, init_std(in_dim, act));
        std::normal_distribution<float> d2(0.0f, init_std(hidden_dim, act));

        for (auto& w : W1) w = d1(rng);
        for (auto& w : W2) w = d2(rng);
    }

    void softmax(const std::vector<float>& z, std::vector<float>& p) const {
        p.resize(out_dim);
        float m = *std::max_element(z.begin(), z.end());
        float sum = 0.0f;
        for (int i = 0; i < out_dim; ++i) {
            p[i] = std::exp(z[i] - m);
            sum += p[i];
        }
        for (int i = 0; i < out_dim; ++i) {
            p[i] /= sum;
        }
    }

    void forward(const float* x,
                 std::vector<float>& z1,
                 std::vector<float>& a1,
                 std::vector<float>& z2,
                 std::vector<float>& p) const {
        z1.assign(hidden_dim, 0.0f);
        a1.assign(hidden_dim, 0.0f);
        z2.assign(out_dim, 0.0f);

        for (int h = 0; h < hidden_dim; ++h) {
            float s = b1[h];
            const float* w = &W1[static_cast<size_t>(h) * in_dim];
            for (int i = 0; i < in_dim; ++i) {
                s += w[i] * x[i];
            }
            z1[h] = s;
            a1[h] = activate(s, act);
        }

        for (int o = 0; o < out_dim; ++o) {
            float s = b2[o];
            const float* w = &W2[static_cast<size_t>(o) * hidden_dim];
            for (int h = 0; h < hidden_dim; ++h) {
                s += w[h] * a1[h];
            }
            z2[o] = s;
        }

        softmax(z2, p);
    }

    std::pair<float, float> evaluate(const Dataset& ds) const {
        std::vector<float> z1, a1, z2, p;
        float total_loss = 0.0f;
        int correct = 0;

        for (int n = 0; n < ds.n; ++n) {
            const float* x = &ds.x[static_cast<size_t>(n) * in_dim];
            int y = ds.y[n];

            forward(x, z1, a1, z2, p);

            total_loss += -std::log(std::max(p[y], 1e-12f));

            int pred = int(std::max_element(p.begin(), p.end()) - p.begin());
            if (pred == y) correct++;
        }

        return {total_loss / ds.n, float(correct) / ds.n};
    }

    float train_epoch(const Dataset& train, int batch_size, float lr) {
        std::vector<int> idx(train.n);
        std::iota(idx.begin(), idx.end(), 0);
        std::shuffle(idx.begin(), idx.end(), rng);

        float epoch_loss = 0.0f;

        std::vector<float> dW1(static_cast<size_t>(hidden_dim) * in_dim);
        std::vector<float> db1(hidden_dim);
        std::vector<float> dW2(static_cast<size_t>(out_dim) * hidden_dim);
        std::vector<float> db2(out_dim);

        std::vector<float> z1, a1, z2, p, dz1(hidden_dim), dz2(out_dim);

        for (int start = 0; start < train.n; start += batch_size) {
            int end = std::min(start + batch_size, train.n);
            int bs = end - start;

            std::fill(dW1.begin(), dW1.end(), 0.0f);
            std::fill(db1.begin(), db1.end(), 0.0f);
            std::fill(dW2.begin(), dW2.end(), 0.0f);
            std::fill(db2.begin(), db2.end(), 0.0f);

            for (int t = start; t < end; ++t) {
                int n = idx[t];
                const float* x = &train.x[static_cast<size_t>(n) * in_dim];
                int y = train.y[n];

                forward(x, z1, a1, z2, p);

                epoch_loss += -std::log(std::max(p[y], 1e-12f));

                // output gradient: softmax + cross-entropy
                for (int o = 0; o < out_dim; ++o) dz2[o] = p[o];
                dz2[y] -= 1.0f;

                // grads for W2, b2
                for (int o = 0; o < out_dim; ++o) {
                    db2[o] += dz2[o];
                    for (int h = 0; h < hidden_dim; ++h) {
                        dW2[static_cast<size_t>(o) * hidden_dim + h] += dz2[o] * a1[h];
                    }
                }

                // hidden gradients
                for (int h = 0; h < hidden_dim; ++h) {
                    float s = 0.0f;
                    for (int o = 0; o < out_dim; ++o) {
                        s += W2[static_cast<size_t>(o) * hidden_dim + h] * dz2[o];
                    }
                    dz1[h] = s * activate_derivative_from_z(z1[h], act);
                }

                // grads for W1, b1
                for (int h = 0; h < hidden_dim; ++h) {
                    db1[h] += dz1[h];
                    float* row = &dW1[static_cast<size_t>(h) * in_dim];
                    for (int i = 0; i < in_dim; ++i) {
                        row[i] += dz1[h] * x[i];
                    }
                }
            }

            float scale = lr / bs;

            for (size_t i = 0; i < W1.size(); ++i) W1[i] -= scale * dW1[i];
            for (size_t i = 0; i < b1.size(); ++i) b1[i] -= scale * db1[i];
            for (size_t i = 0; i < W2.size(); ++i) W2[i] -= scale * dW2[i];
            for (size_t i = 0; i < b2.size(); ++i) b2[i] -= scale * db2[i];
        }

        return epoch_loss / train.n;
    }
};

int main() {
    try {
        // ---- settings ----
        const std::string data_dir = "mnist";
        const int input_dim = 28 * 28;
        const int hidden_dim = 64;
        const int output_dim = 10;
        const int epochs = 5;
        const int batch_size = 64;
        const float learning_rate = 0.01f;

        // For faster tests, reduce these:
        const size_t train_limit = 60000; // try 10000 if your machine is slow
        const size_t test_limit  = 10000;

        // ---- get data ----
        download_mnist(data_dir);

        Dataset train = load_mnist(
            data_dir + "/train-images-idx3-ubyte",
            data_dir + "/train-labels-idx1-ubyte",
            train_limit
        );

        Dataset test = load_mnist(
            data_dir + "/t10k-images-idx3-ubyte",
            data_dir + "/t10k-labels-idx1-ubyte",
            test_limit
        );

        std::cout << "Train samples: " << train.n << "\n";
        std::cout << "Test samples : " << test.n << "\n\n";

        std::vector<Activation> acts = {
            Activation::RELU,
            Activation::SELU,
            Activation::SIGMOID,
            Activation::TANH
        };

        std::ofstream csv("activation_compare.csv");
        csv << "activation,epoch,train_loss,test_loss,test_accuracy\n";

        std::cout << std::fixed << std::setprecision(4);

        for (auto act : acts) {
            Net net(input_dim, hidden_dim, output_dim, act, 42);

            std::cout << "=== Activation: " << act_name(act) << " ===\n";
            for (int epoch = 1; epoch <= epochs; ++epoch) {
                float train_loss = net.train_epoch(train, batch_size, learning_rate);
                auto [test_loss, test_acc] = net.evaluate(test);

                std::cout
                    << "epoch " << epoch
                    << " | train_loss = " << train_loss
                    << " | test_loss = " << test_loss
                    << " | test_acc = " << test_acc
                    << "\n";

                csv << act_name(act) << ","
                    << epoch << ","
                    << train_loss << ","
                    << test_loss << ","
                    << test_acc << "\n";
            }
            std::cout << "\n";
        }

        csv.close();
        std::cout << "Saved results to activation_compare.csv\n";
    }
    catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << "\n";
        return 1;
    }

    return 0;
}