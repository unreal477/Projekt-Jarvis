#pragma once
#include <istream>
#include <ostream>
#include <random>
#include <vector>

struct Layer {
    std::size_t in_size{};
    std::size_t out_size{};
    std::vector<double> weights;
    std::vector<double> biases;
    bool linear_output{false};
    bool softmax_output{false};

    Layer(std::size_t in_n, std::size_t out_n, std::mt19937& rng, bool linear = false, bool softmax = false);
    static double activate(double x, bool linear);
    std::size_t idx(std::size_t n, std::size_t i) const;
    static double sigmoid(double x);
    std::vector<double> forward(const std::vector<double>& input) const;
};

void save_layer(const Layer& layer, std::ostream& out);
bool load_layer(Layer& layer, std::istream& in);

void train_step(Layer& h1, Layer& h2, Layer& h3, Layer& out_layer,
                const std::vector<double>& input, 
                const std::vector<double>& target,
                double lr = 0.005);