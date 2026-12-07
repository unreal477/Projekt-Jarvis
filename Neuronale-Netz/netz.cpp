#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

struct Layer {
    std::size_t in_size{};                                                      // ---Speichert, wie viele Eingänge diese Schicht erwartet---
    std::size_t out_size{};                                                     // ---Speichert, wie viele Neuronen/Ausgänge diese Schicht hat---
    std::vector<double> weights;                                                // ---Ein einziger flacher Vektor für alle Gewichte (out_size * in_size)---
    std::vector<double> biases;                                                 // ---Ein Vektor mit einem Bias-Wert pro Ausgangs-Neuron---
    bool linear_output{false};                                                  // ---true = lineare Ausgabe (f(x) = x), false = Sigmoid---

    // ===|Konstruktor mit optionalem "linear"-Flag (Standard: false = Sigmoid)|===
    Layer(std::size_t in_n, std::size_t out_n, std::mt19937& rng, bool linear = false)
        : in_size(in_n),
        out_size(out_n),
        weights(in_n * out_n),
        biases(out_n),
        linear_output(linear) {
            std::uniform_real_distribution<double> dist(-1.0, 1.0);
            for (double& w : weights) w = dist(rng);
            for (double& b: biases) b = dist(rng);
    }
    
    // ===|Waehlt zwischen linearer Ausgabe und Sigmoid-Aktivierung|===
    static double activate(double x, bool linear) {
        return linear ? x : sigmoid(x);
    }

    // ===|Rechnet 2D-Position (Neuron n, Eingang i) in den 1D-Index des flachen Vektors um|===
    std::size_t idx(std::size_t n, std::size_t i) const {
        return n * in_size + i;
    }

    // ===|Aktivierungsfunktion: Drueckt beliebige Werte in den Bereich (0.0, 1.0)|===
    static double sigmoid(double x) {
        return 1.0 / (1.0 + std::exp(-x));
    }

    // ===|Forward Pass: Berechnet aus dem Eingabevektor die Ausgaben aller Neuronen|===
    std::vector<double> forward(const std::vector<double>& input) const {
        std::vector<double> output(out_size, 0.0);                  // ---Ergebnisvektor mit 0.0 vorbelegen---

        // ===|Ueber jedes Ausgangs-Neuron n laufen|===
        for (std::size_t n = 0; n < out_size; ++n) {
            double sum = biases[n];                                         // ---Startwert der Summe ist der Bias des Neurons---

            // ===|Alle Eingaenge i mit ihrem jeweiligen Gewicht multiplizieren und aufsummieren|===
            for (std::size_t i = 0; i < in_size; ++i) {
                sum += weights[idx(n, i)] * input [i];
            }

            output[n] = activate(sum, linear_output);             // ---Aktivierung auf die Gesamtsumme anwenden---
        }

        return output;                                                      // ---Berechnete Schicht-Ausgabe zurueckgeben---
    }
};

//===============================================================
//===|Speichert weights und biases einer Schicht in die Datei|===
//===============================================================
void save_layer(const Layer& layer, std::ostream& out) {
    out << std::setprecision(17);                                 // ---Volle double-Genauigkeit beim Schreiben sichern---
    for (double w : layer.weights) {
        out << w << ' ';                                            // ---Jedes Gewicht mit Leerzeichen trennen---
    }
    for (double b : layer.biases) {
        out << b << ' ';                                            // ---Jeden Bias mit Leerzeichen trennen---
    }
    out << '\n';                                                    // ---Zeilenende nach jeder Schicht---
}

//===============================================================
//===|Laedt weights und biases einer Schicht aus der Datei|======
//===============================================================
bool load_layer(Layer& layer, std::istream& in) {
    for (double& w : layer.weights) {
        if (!(in >> w)) return false;                               // ---Fehlschlag bei defekter oder zu kurzer Datei---
    }
    for (double& b : layer.biases) {
        if (!(in >> b)) return false;
    }
    return true;                                                    // ---Erfolgreich alle Gewichte und Biases geladen---
}

//================================================================================================================
//===|Ein Trainingsschritt per Backpropagation: Berechnet exakte Gradienten rueckwaerts durch alle Schichten|===
//================================================================================================================
void train_step(Layer& h1, Layer& h2, Layer& h3, Layer& out_layer,
                const std::vector<double>& input, double target, double lr = 0.005) {
    
    // ===|1. Forward Pass und Zwischenaktivierungen aller Schichten merken|===
    std::vector<double> a1 = h1.forward(input);                        // ---Ausgaben von Hidden Layer 1---
    std::vector<double> a2 = h2.forward(a1);                    // ---Ausgaben von Hidden Layer 2---
    std::vector<double> a3 = h3.forward(a2);                    // ---Ausgaben von Hidden Layer 3---
    std::vector<double> out = out_layer.forward(a3);            // ---Finale vorhersage des Output Layer---

    // ===|2. Fehler-Delta am Output Layer berechnen (Loss = 0.5 * (pred - target)^2)|===
    std::vector<double> delta_out(out_layer.out_size, 0.0);
    for (std::size_t n = 0; n < out_layer.out_size; ++n) {
        double d_loss = (n == 0) ? (out[n] -target) : 0.0;                          // ---Ableitung des Loss nach der Ausgabe---
        double deriv = out_layer.linear_output ? 1.0 : (out[n] * (1.0 - out[n]));   // ---Ableitung der Aktivierung---
        delta_out[n] = d_loss * deriv;                                              // ---Fehler-Delta des Ausgangsneurons---
    }

    // ===|3. Fehler-Delta rueckwaerts durch Hidden Layer 3 schieben|===
    std::vector<double> delta3(h3.out_size, 0.0);
    for (std::size_t j = 0; j < h3.out_size; ++j) {
        double err = 0.0;
        for (std::size_t n = 0; n < out_layer.out_size; ++n) {
            err += out_layer.weights[out_layer.idx(n, j)] * delta_out[n];           // ---Fehlerbeitrag ueber Ausgangsgewichte---
        }
        double deriv = h3.linear_output ? 1.0 : (a3[j] * (1.0 - a3[j]));              // ---Sigmoid-Ableitung a * (1 - a)---
        delta3[j] = err * deriv;
    }

    // ===|4. Fehler-Delta rueckwaerts durch Hidden Layer 2 schieben|===
    std::vector<double> delta2(h2.out_size, 0.0);
    for (std::size_t j = 0; j < h2.out_size; ++j) {
        double err = 0.0;
        for (std::size_t n = 0; n < h3.out_size; ++n) {
            err += h3.weights[h3.idx(n, j)] * delta3[n];
        }
        double deriv = h2.linear_output ? 1.0 : (a2[j] * (1.0 - a2[j]));
        delta2[j] = err * deriv;
    }

    // ===|5. Fehler-Delta rueckwaerts durch Hidden Layer 1 schieben|===
    std::vector<double> delta1(h1.out_size, 0.0);
    for (std::size_t j = 0; j < h1.out_size; ++j) {
        double err = 0.0;
        for (std::size_t n = 0; n < h2.out_size; ++n) {
            err += h2.weights[h2.idx(n, j)] * delta2[n];
        }
        double deriv = h1.linear_output ? 1.0 : (a1[j] * (1.0 - a1[j]));
        delta1[j] = err * deriv;
    }

    // ===|6. Gewichte und Biases aller Schichten per Gradientenabstieg aktualisieren|===
    auto apply_grads = [&](Layer& layer, const std::vector<double>& prev_act, const std::vector<double>& delta) {
        for (std::size_t n = 0; n < layer.out_size; ++n) {
            for (std::size_t i = 0; i < layer.in_size; ++i) {
                layer.weights[layer.idx(n, i)] -= lr * delta[n] * prev_act[i];          // ---Gewicht Richtung weniger Fehler schieben---
            }
            layer.biases[n] -= lr * delta[n];                                           // ---Bias ebenfalls anpassen---
        }
    };

    // ===|Schichten von hinten nach vorne aktualisieren|===
    apply_grads(out_layer, a3, delta_out);
    apply_grads(h3, a2, delta3);
    apply_grads(h2, a1, delta2);
    apply_grads(h1, input, delta1);
}

int main() {
    std::mt19937 rng (42);

    Layer hidden1(10, 30, rng, false);
    Layer hidden2(30, 15, rng, false);
    Layer hidden3(15, 5, rng, false);
    Layer output_layer(5, 1, rng, true);

    const std::string weights_file = "model_weights.txt";
    bool loaded = false;

    std::ifstream in(weights_file);                                                       // ---Pruefen, ob bereits gespeicherte Gewichte existieren---
    if (in.is_open()) {
        loaded = load_layer(hidden1, in) &&
        load_layer(hidden2, in) &&
        load_layer(hidden3, in) &&
        load_layer(output_layer, in);
    }

    if (!loaded) {                                                                          // ---Nur trainieren, wenn noch nichts gespeichert wurde---
        std::vector<double> samples = {0.0, 1.0, 2.0, 3.0, 4.0};
        for (int epoch = 0; epoch < 20000; ++epoch) {
            std::shuffle(samples.begin(), samples.end(), rng);
            for (double x : samples) {
                std::vector<double> inp(10, 0.0);
                inp[0] = x;
                train_step(hidden1, hidden2, hidden3, output_layer, inp ,x, 0.005);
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

    // ===|Zahl von Benutzer einlesen und ausgeben|===
    std::string line;

    while (true) {
        std::cout << "Zahl eingeben ode 'q' zum Beenden:";
        if (!(std::cin >> line)) {
            break;
        }

        if (line == "q" || line == "Q") {
            break;
        }

        try {
            double x = std::stod(line);

            std::vector<double> input(10, 0.0);
            input[0] = x;
            std::vector<double> h1 = hidden1.forward(input);
            std::vector<double> h2 = hidden2.forward(h1);
            std::vector<double> h3 = hidden3.forward(h2);
            std::vector<double> out = output_layer.forward(h3);

            std::cout << "Ausgabe:" << out[0] << '\n';
        }
        catch (...) {
            std::cout << "Ungueltige Eingabe, bitte Zahl oder  'q' eingeben. \n";
        }
    }

    return 0;
}