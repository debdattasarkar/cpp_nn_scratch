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

// ======================================================
// MNIST LOADER
// ======================================================

int read_be_int(std::ifstream& f) {
    unsigned char b[4];
    f.read((char*)b, 4);
    return (int(b[0]) << 24) | (int(b[1]) << 16) | (int(b[2]) << 8) | int(b[3]);
}

void download_mnist(const std::string& dir) {
    fs::create_directories(dir);

    std::vector<std::string> files = {
        "train-images-idx3-ubyte.gz",
        "train-labels-idx1-ubyte.gz",
        "t10k-images-idx3-ubyte.gz",
        "t10k-labels-idx1-ubyte.gz"
    };

    std::vector<std::string> mirrors = {
        "https://ossci-datasets.s3.amazonaws.com/mnist/",
        "http://yann.lecun.com/exdb/mnist/"
    };

    for (const auto& gz : files) {
        std::string raw = gz.substr(0, gz.size() - 3);
        fs::path raw_path = fs::path(dir) / raw;
        fs::path gz_path  = fs::path(dir) / gz;

        if (fs::exists(raw_path)) continue;

        bool ok = false;
        for (const auto& base : mirrors) {
            std::string cmd = "curl -L --fail -o \"" + gz_path.string() + "\" \"" + base + gz + "\"";
            if (std::system(cmd.c_str()) == 0) {
                ok = true;
                break;
            }
        }
        if (!ok) throw std::runtime_error("Download failed: " + gz);

        std::string unzip = "gzip -df \"" + gz_path.string() + "\"";
        if (std::system(unzip.c_str()) != 0) {
            throw std::runtime_error("Unzip failed: " + gz);
        }
    }
}

struct Dataset {
    int n = 0;
    int rows = 0;
    int cols = 0;
    std::vector<float> x;               // n * 784
    std::vector<unsigned char> y;       // n
};

Dataset load_mnist(const std::string& image_file,
                   const std::string& label_file,
                   int limit = 0) {
    std::ifstream img(image_file, std::ios::binary);
    std::ifstream lab(label_file, std::ios::binary);

    if (!img) throw std::runtime_error("Cannot open image file");
    if (!lab) throw std::runtime_error("Cannot open label file");

    int img_magic = read_be_int(img);
    int num_images = read_be_int(img);
    int rows = read_be_int(img);
    int cols = read_be_int(img);

    int lab_magic = read_be_int(lab);
    int num_labels = read_be_int(lab);

    if (img_magic != 2051 || lab_magic != 2049) {
        throw std::runtime_error("Bad MNIST format");
    }

    int n = std::min(num_images, num_labels);
    if (limit > 0) n = std::min(n, limit);

    Dataset ds;
    ds.n = n;
    ds.rows = rows;
    ds.cols = cols;
    ds.x.resize(n * rows * cols);
    ds.y.resize(n);

    std::vector<unsigned char> buf(rows * cols);

    for (int i = 0; i < n; i++) {
        img.read((char*)buf.data(), rows * cols);
        for (int j = 0; j < rows * cols; j++) {
            ds.x[i * rows * cols + j] = buf[j] / 255.0f;
        }
    }

    lab.read((char*)ds.y.data(), n);
    return ds;
}

// ======================================================
// ACTIVATIONS
// ======================================================

enum class Activation {
    RELU,
    SELU,
    SIGMOID,
    TANH
};

std::string name_of(Activation a) {
    switch (a) {
        case Activation::RELU: return "relu";
        case Activation::SELU: return "selu";
        case Activation::SIGMOID: return "sigmoid";
        case Activation::TANH: return "tanh";
    }
    return "unknown";
}

float act(float z, Activation a) {
    switch (a) {
        case Activation::RELU:
            return z > 0 ? z : 0;
        case Activation::SELU: {
            const float alpha = 1.67326324f;
            const float scale = 1.05070098f;
            return z > 0 ? scale * z : scale * alpha * (std::exp(z) - 1.0f);
        }
        case Activation::SIGMOID:
            return 1.0f / (1.0f + std::exp(-z));
        case Activation::TANH:
            return std::tanh(z);
    }
    return z;
}

float dact(float z, Activation a) {
    switch (a) {
        case Activation::RELU:
            return z > 0 ? 1.0f : 0.0f;
        case Activation::SELU: {
            const float alpha = 1.67326324f;
            const float scale = 1.05070098f;
            return z > 0 ? scale : scale * alpha * std::exp(z);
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

// ======================================================
// SIMPLE FEED FORWARD NETWORK WITH BACKPROP
// 784 -> 64 -> 10
// ======================================================

struct Net {
    int in_dim = 784;
    int hidden_dim = 64;
    int out_dim = 10;
    Activation activation;

    std::vector<float> W1; // hidden_dim x in_dim
    std::vector<float> b1; // hidden_dim
    std::vector<float> W2; // out_dim x hidden_dim
    std::vector<float> b2; // out_dim

    std::mt19937 rng;

    Net(Activation a, int seed = 42) : activation(a), rng(seed) {
        W1.resize(hidden_dim * in_dim);
        b1.assign(hidden_dim, 0.0f);
        W2.resize(out_dim * hidden_dim);
        b2.assign(out_dim, 0.0f);

        float s1 = std::sqrt(1.0f / in_dim);
        float s2 = std::sqrt(1.0f / hidden_dim);
        if (activation == Activation::RELU) {
            s1 = std::sqrt(2.0f / in_dim);
            s2 = std::sqrt(2.0f / hidden_dim);
        }

        std::normal_distribution<float> d1(0.0f, s1);
        std::normal_distribution<float> d2(0.0f, s2);

        for (auto& w : W1) w = d1(rng);
        for (auto& w : W2) w = d2(rng);
    }

    void forward(const float* x,
                 std::vector<float>& z1,
                 std::vector<float>& a1,
                 std::vector<float>& z2,
                 std::vector<float>& p) {
        z1.assign(hidden_dim, 0.0f);
        a1.assign(hidden_dim, 0.0f);
        z2.assign(out_dim, 0.0f);
        p.assign(out_dim, 0.0f);

        // hidden layer
        for (int h = 0; h < hidden_dim; h++) {
            float sum = b1[h];
            for (int i = 0; i < in_dim; i++) {
                sum += W1[h * in_dim + i] * x[i];
            }
            z1[h] = sum;
            a1[h] = act(sum, activation);
        }

        // output layer
        for (int o = 0; o < out_dim; o++) {
            float sum = b2[o];
            for (int h = 0; h < hidden_dim; h++) {
                sum += W2[o * hidden_dim + h] * a1[h];
            }
            z2[o] = sum;
        }

        // softmax
        float mx = *std::max_element(z2.begin(), z2.end());
        float s = 0.0f;
        for (int o = 0; o < out_dim; o++) {
            p[o] = std::exp(z2[o] - mx);
            s += p[o];
        }
        for (int o = 0; o < out_dim; o++) {
            p[o] /= s;
        }
    }

    float train_one_sample(const float* x, int y, float lr) {
        std::vector<float> z1, a1, z2, p;
        forward(x, z1, a1, z2, p);

        float loss = -std::log(std::max(p[y], 1e-12f));

        // ==========================
        // BACKPROPAGATION STARTS HERE
        // ==========================

        // output gradient
        std::vector<float> dz2(out_dim);
        for (int o = 0; o < out_dim; o++) dz2[o] = p[o];
        dz2[y] -= 1.0f;

        // hidden gradient
        std::vector<float> dz1(hidden_dim, 0.0f);
        for (int h = 0; h < hidden_dim; h++) {
            float sum = 0.0f;
            for (int o = 0; o < out_dim; o++) {
                sum += W2[o * hidden_dim + h] * dz2[o];
            }
            dz1[h] = sum * dact(z1[h], activation);
        }

        // update W2, b2
        for (int o = 0; o < out_dim; o++) {
            for (int h = 0; h < hidden_dim; h++) {
                W2[o * hidden_dim + h] -= lr * dz2[o] * a1[h];
            }
            b2[o] -= lr * dz2[o];
        }

        // update W1, b1
        for (int h = 0; h < hidden_dim; h++) {
            for (int i = 0; i < in_dim; i++) {
                W1[h * in_dim + i] -= lr * dz1[h] * x[i];
            }
            b1[h] -= lr * dz1[h];
        }

        return loss;
    }

    float train_epoch(const Dataset& train, float lr) {
        std::vector<int> idx(train.n);
        std::iota(idx.begin(), idx.end(), 0);
        std::shuffle(idx.begin(), idx.end(), rng);

        float total_loss = 0.0f;
        for (int k = 0; k < train.n; k++) {
            int n = idx[k];
            const float* x = &train.x[n * in_dim];
            int y = train.y[n];
            total_loss += train_one_sample(x, y, lr);
        }
        return total_loss / train.n;
    }

    float test_accuracy(const Dataset& test) {
        int correct = 0;
        std::vector<float> z1, a1, z2, p;

        for (int n = 0; n < test.n; n++) {
            const float* x = &test.x[n * in_dim];
            int y = test.y[n];

            forward(x, z1, a1, z2, p);
            int pred = int(std::max_element(p.begin(), p.end()) - p.begin());
            if (pred == y) correct++;
        }
        return float(correct) / test.n;
    }
};

// ======================================================
// MAIN
// ======================================================

int main() {
    try {
        std::string dir = "mnist";
        download_mnist(dir);

        // use smaller subset first to keep it simple and faster
        Dataset train = load_mnist(dir + "/train-images-idx3-ubyte",
                                   dir + "/train-labels-idx1-ubyte",
                                   10000);

        Dataset test = load_mnist(dir + "/t10k-images-idx3-ubyte",
                                  dir + "/t10k-labels-idx1-ubyte",
                                  2000);

        std::vector<Activation> activations = {
            Activation::RELU,
            Activation::SELU,
            Activation::SIGMOID,
            Activation::TANH
        };

        int epochs = 5;
        float lr = 0.01f;

        std::ofstream csv("compare.csv");
        csv << "activation,epoch,train_loss,test_accuracy\n";

        std::cout << std::fixed << std::setprecision(4);

        for (auto a : activations) {
            Net net(a, 42);

            std::cout << "\n=== " << name_of(a) << " ===\n";
            for (int epoch = 1; epoch <= epochs; epoch++) {
                float train_loss = net.train_epoch(train, lr);
                float acc = net.test_accuracy(test);

                std::cout << "epoch " << epoch
                          << " | train_loss = " << train_loss
                          << " | test_accuracy = " << acc << "\n";

                csv << name_of(a) << ","
                    << epoch << ","
                    << train_loss << ","
                    << acc << "\n";
            }
        }

        csv.close();
        std::cout << "\nSaved results to compare.csv\n";
    }
    catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << "\n";
        return 1;
    }

    return 0;
}