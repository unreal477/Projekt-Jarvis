#include <cmath>
#include <iostream>
#include <random>
#include <vector>

struct Layer {
    std::size_t in_size{};              // ---Speichert, wie viele Eingänge diese Schicht erwartet---
    std::size_t out_size{};             // ---Speichert, wie viele Neuronen/Ausgänge diese Schicht hat---
    std::vector<double> weights;        // ---Ein einziger flacher Vektor für alle Gewichte (out_size * in_size)---
    std::vector<double> biases;         // ---Ein Vektor mit einem Bias-Wert pro Ausgangs-Neuron---

    // ===|Konstruktor: Reserviert Speicher und fuellt Gewichte & Biases mit Zufallswerten|===
    Layer(std::size_t in_n, std::size_t out_n, std::mt19937& rng)
        : in_size(in_n),
        out_size(out_n),
        weights(in_n * out_n),
        biases(out_n) {
            std::uniform_real_distribution<double> dist(-1.0, 1.0);     // ---Gleichverteilung [-1, 1]---
            for (double& w : weights) w = dist(rng);                  // ---Jedes Gewicht zufaellig testen---
            for (double& b : biases) b = dist(rng);                   // ---Jedes Biase zufaellig setzen---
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

            output[n] = sigmoid(sum);                                    // ---Aktivierung auf die Gesamtsumme anwenden---
        }

        return output;                    // ---Berechnet Schicht-Ausgabe zurueckgeben---
    }
};

int main() {
    std::mt19937 rng(42);             // ---Zufallsgenerator mit festem Seed (immer gleiche Testwerte)---

    Layer hidden1(5, 10, rng);                        // ---Hidden Layer: 5 Eingaenge -> 10 Neuronen---
    Layer hidden2(10, 5, rng);                        // ---Hidden Layer2: 10 eingaenge -> 5 ausgaenge---               
    Layer output_layer(5, 1, rng);                  // ---Output Layer: 5 Eingaenge -> 2 Augaenge---

    std::vector<double> input = {0.0, 1.0, 2.0, 3.0, 4.0};            // ---Test-Eingabe aus 0 bis 4---
    std::vector<double> h1 = hidden1.forward(input);                    // ---Durch erste Schicht schicken---
    std::vector<double> h2 = hidden2.forward(h1);                       // ---Durch 2.Schritt schicken---
    std::vector<double> out = output_layer.forward(h2);          // ---durch Ausgabeschicht schicken---

    // ===|Ergebnisse zeile fuer Zeile ausgeben|===
    for (double y : out) {
        std::cout << y << '\n';
    }

    return 0;
}