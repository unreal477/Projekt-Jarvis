#include <cmath>
#include <iostream>
#include <random>
#include <vector>
#include <algorithm>
#include <string>
#include <fstream>

struct Layer {
    std::size_t in_size{};              // ---Speichert, wie viele Eingänge diese Schicht erwartet---
    std::size_t out_size{};             // ---Speichert, wie viele Neuronen/Ausgänge diese Schicht hat---
    std::vector<double> weights;        // ---Ein einziger flacher Vektor für alle Gewichte (out_size * in_size)---
    std::vector<double> biases;         // ---Ein Vektor mit einem Bias-Wert pro Ausgangs-Neuron---

    // ===|Konstruktor mit optionalem "linear"-Flag (Standard: false = Sigmoid)|===
    Layer(std::size_t in_n, std::size_t out_n, std::mt19937& rng, bool linear = false)
        : in_size(in_n),
          out_size(out_n),
          weights(in_n * out_n),
          biases(out_n),
          linear_output(linear) {
        std::uniform_real_distribution<double> dist(-1.0, 1.0);
        for (double& w : weights) w = dist(rng);
        for (double& b : biases) b = dist(rng);
    }

    bool linear_output{false};                                              // ---true = lineare Ausgabe (f(x) = x), false = Sigmoid---

    // ===|Waehlt zwischen linear Ausgaben und sigmoid-Aktivierung|===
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

        // ===|ueber jedes Ausgangs-Neuron n laufen|===
        for (std::size_t n = 0; n < out_size; ++n) {
            double sum = biases[n];                                         // ---Startwert der Summe ist der Bias des Neurons---

            // ===|Alle Eingaenge i mit ihrem jeweiligen Gewicht multiplizieren und aufsummieren|===
            for (std::size_t i = 0; i < in_size; ++i) {
                sum += weights[idx(n, i)] * input[i];
            }

            output[n] = activate(sum, linear_output);                                    // ---Aktivierung auf die Gesamtsumme anwenden---
        }

        return output;                    // ---Berechnet Schicht-Ausgabe zurueckgeben---
    }
};

//===============================================================
//===|Speichert weights und biases einer Schicht ni die Datei|===
void save_layer(const Layer& layer, std::ostream& out) {
    for (double w : layer.weights) {
        out << w << ' ';                                        // ---Jedes Gewicht mit Leerzeichen trennen---
    }
    for (double b : layer.biases) {     
        out << b << ' ';                                        // ---Jeden Bias mit Leerzeichen trennen---
    }
    out << '\n';                                                // ---Zeilenende nach jeder Schicht---
}

// ===|Laedt weights und biases einer schicht aus der Datei|===
bool load_layer(Layer& layer, std::istream& in) {
    for (double& w : layer.weights) {
        if (!(in >> w)) return false;                           // ---Fehlschlag bei defekter oder zu kurzer Datei---
    }
    for (double& b : layer.biases) {
        if (!(in >> b)) return false;
    }
    return true;
}
//=============================================================

//================================================================================================================
//===Ein Trainingsschritt: Passt Gewichte und Biases leicht an, damit "input" moeglichst nahe an "target" kommt===
//================================================================================================================

void train_step(Layer& h1, Layer& h2, Layer& h3, Layer& out_layer,
                const std::vector<double>& input, double target, double lr = 0.005) {
    const double eps = 1e-5;                        // ---Sehr kleine Schrittweite (0.00001) fuer numerische Ableitung---

    // ===|Berechnet den quadratischen Fehler (Loss) fuer die aktuelle Vorhersage|===
    auto loss_fn = [&]() {
        double pred = out_layer.forward(h3.forward(h2.forward(h1.forward(input))))[0];       // ---Forward Pass durch alle 3 Schichten---
        double diff = pred -target;                                                           // ---Abweichung zum Zielwert---
        return 0.5 * diff * diff;                                                             // ---Fehlerwert (immer >= 0)---
    };

    // ===|Optimiert alle Gewichte und Biases einer Schicht per Gradientenabstieg|===
    auto optimize_layer = [&](Layer& layer) {
        for (double& w : layer.weights) {                               // ---Jedes Gewicht einzeln durchgehen---
            double orig = w;                                            // ---Ursprungswert merken---
            double base_loss = loss_fn();                               // ---Fehler vor der Aenderung merken---
            w += eps;                                                   // ---Gewicht minimal erhoehen---
            double grad = (loss_fn() - base_loss) / eps;                // ---Steigung (Ableitung) des Fehlers berechnen---
            w = orig - lr * grad;                                       // ---Gewicht ein Stueck in Richtung weniger Fehler schieben---
        }

        for (double& b : layer.biases) {                                // ---Jeden Bias auf dieselbe Weise anpassen---
            double orig = b;
            double base_loss = loss_fn();
            b += eps;
            double grad = (loss_fn() - base_loss) / eps;
            b = orig - lr * grad;
        }
    };

    // ===|Schichten von hinten nach vorne optimieren|===
    optimize_layer(out_layer);
    optimize_layer(h3);
    optimize_layer(h2);
    optimize_layer(h1);
}

int main() {
    std::mt19937 rng(42);                                               // ---Zufallsgenerator zuerst anlegen---

    Layer hidden1(10, 30, rng, false);                                   // ---Hidden Layer 1 (Sigmoid)---
    Layer hidden2(30, 15, rng, false);                                   // ---Hidden Layer 2 (Sigmoid)---
    Layer hidden3(15, 5, rng, false);                                    // ---Hidden Layer 3 (Sigmoid)---
    Layer output_layer(5, 1, rng, true);                                 // ---Output Layer (linear, damit Werte groesser als 1 moeglich sind)---

    const std::string weights_file = "model_weights.txt";      // ---Speicherdatei fuer das trainierte Netz---
    bool loaded = false;

    std::ifstream in (weights_file);                        // ---Pruefen, ob bereits gespeicherte Gewichte existieren---
    if (in.is_open()) {
        loaded = load_layer(hidden1, in) &&
                load_layer(hidden2, in ) &&
                load_layer(hidden3, in) &&
                load_layer(output_layer, in);

    }
    if (!loaded) {                                                          // ---Nur trainieren, wenn noch nichts gespeichert wurde---
        std::vector<double> samples = {0.0, 1.0, 2.0, 3.0, 4.0};
        for (int epoch = 0; epoch < 20000; ++epoch) {
            std::shuffle(samples.begin(), samples.end(), rng);
            for (double x : samples) {
                std::vector<double> inp(10, 0.0);
                inp[0] = x;
                train_step(hidden1, hidden2, hidden3, output_layer, inp, x, 0.005);
            }
        }
        std::ofstream out(weights_file);                    // ---Trainierte Werte dauerhaft sichern---
        if (out.is_open()) {
            save_layer(hidden1, out);
            save_layer(hidden2, out);
            save_layer(hidden3, out);
            save_layer(output_layer, out);
        }
    }

    // ===|Zahl vom Benutzer einlesen und ausgeben|===
    std::string line;

    while (true) {
        std::cout << "Zahl eingeben oder 'q' zum Beenden: ";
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

            std::cout << "Ausgabe: " << out[0] << '\n';
        }
        catch (...) {
            std::cout << "Ungueltige Eingabe, bitte Zahl oder 'q' eingeben.\n";
        }
    }

    return 0;
}