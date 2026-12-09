#include "../Neuronale-Netz/netz.hpp"

#include <algorithm>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

// Wandelt eine eingegebene Zahl in den 10er-Eingabevektor fuer das Netz um
static std::vector<double> make_number_input(double x) {
    std::vector<double> inp(10, 0.0);
    inp[0] = x;
    return inp;
}

int main() {
    std::mt19937 rng(42);
    Layer hidden1(10, 30, rng, false);
    Layer hidden2(30, 15, rng, false);
    Layer hidden3(15, 5, rng, false);
    Layer output_layer(5, 1, rng, true);

    const std::string weights_file = "model_weights.txt";
    bool loaded = false;

    std::ifstream in(weights_file);
    if (in.is_open()) {
        loaded = load_layer(hidden1, in) &&
                 load_layer(hidden2, in) &&
                 load_layer(hidden3, in) &&
                 load_layer(output_layer, in);
    }

    if (!loaded) {
        std::vector<double> samples = {0.0, 1.0, 2.0, 3.0, 4.0, 5.0};
        for (int epoch = 0; epoch < 20000; ++epoch) {
            std::shuffle(samples.begin(), samples.end(), rng);
            for (double x : samples) {
                train_step(hidden1, hidden2, hidden3, output_layer,
                           make_number_input(x), x, 0.005);
            }
        }

        std::ofstream out(weights_file);
        if (out.is_open()) {
            save_layer(hidden1, out);
            save_layer(hidden2, out);
            save_layer(hidden3, out);
            save_layer(output_layer, out);
        }
    }

    std::cout << "Jarvis bereit. Gib eine Zahl ein (oder 'q' zum Beenden):\n";

    std::string line;
    while (std::getline(std::cin, line)) {
        if (line == "q" || line == "Q" || line == "exit") {
            break;
        }
        if (line.empty()) {
            continue;
        }

        // Komma als Dezimaltrennzeichen ebenfalls erlauben (z.B. 2,5 -> 2.5)
        std::replace(line.begin(), line.end(), ',', '.');

        std::istringstream iss(line);
        double zahl = 0.0;
        if (!(iss >> zahl)) {
            std::cout << "Bitte eine gueltige Zahl oder 'q' eingeben.\n";
            continue;
        }

        std::vector<double> feat = make_number_input(zahl);
        std::vector<double> a1 = hidden1.forward(feat);
        std::vector<double> a2 = hidden2.forward(a1);
        std::vector<double> a3 = hidden3.forward(a2);
        std::vector<double> netz_out = output_layer.forward(a3);

        std::cout << "Ausgabe: " << netz_out[0] << '\n';
    }

    return 0;
}