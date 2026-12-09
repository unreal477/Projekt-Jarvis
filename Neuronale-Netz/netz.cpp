#include "netz.hpp"

#include <cmath>
#include <iomanip>

// ===|Konstruktor mit optionalem "linear"-Flag (Standard: false = Sigmoid)|===
Layer::Layer(std::size_t in_n, std::size_t out_n, std::mt19937& rng, bool linear)
    : in_size(in_n),
      out_size(out_n),
      weights(in_n * out_n),
      biases(out_n),
      linear_output(linear) {
    std::uniform_real_distribution<double> dist(-1.0, 1.0);
    for (double& w : weights) w = dist(rng);
    for (double& b : biases) b = dist(rng);
}

// ===|Waehlt zwischen linearer Ausgabe und Sigmoid-Aktivierung|===
double Layer::activate(double x, bool linear) {
    return linear ? x : sigmoid(x);
}

// ===|Rechnet 2D-Position (Neuron n, Eingang i) in den 1D-Index des flachen Vektors um|===
std::size_t Layer::idx(std::size_t n, std::size_t i) const {
    return n * in_size + i;
}

// ===|Aktivierungsfunktion: Drueckt beliebige Werte in den Bereich (0.0, 1.0)|===
double Layer::sigmoid(double x) {
    return 1.0 / (1.0 + std::exp(-x));
}

// ===|Forward Pass: Berechnet aus dem Eingabevektor die Ausgaben aller Neuronen|===
std::vector<double> Layer::forward(const std::vector<double>& input) const {
    std::vector<double> output(out_size, 0.0);                      // ---Ergebnisvektor mit 0.0 vorbelegen---

    // ===|Ueber jedes Ausgangs-Neuron n laufen|===
    for (std::size_t n = 0; n < out_size; ++n) {
        double sum = biases[n];                                     // ---Startwert der Summe ist der Bias des Neurons---

        // ===|Alle Eingaenge i mit ihrem jeweiligen Gewicht multiplizieren und aufsummieren|===
        for (std::size_t i = 0; i < in_size; ++i) {
            sum += weights[idx(n, i)] * input[i];
        }

        output[n] = activate(sum, linear_output);                   // ---Aktivierung auf die Gesamtsumme anwenden---
    }

    return output;                                                  // ---Berechnete Schicht-Ausgabe zurueckgeben---
}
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
                const std::vector<double>& input, double target, double lr) {
    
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