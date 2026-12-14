#pragma once
#include <algorithm>
#include <cctype>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

class Tokenizer {
public:
    std::unordered_map<std::string, int> word_to_id;
    int vocab_size = 0;

    // ---Baut Vokabular aus allen Trainingssaetzen---
    void build(const std::vector<std::string>& sentences) {
        word_to_id.clear();
        for (const auto& s : sentences) {
            for (const auto& w : split(s)) {
                if (word_to_id.find(w) == word_to_id.end()) {
                    word_to_id[w] = (int)word_to_id.size();
                }
            }
        }
        vocab_size = (int) word_to_id.size();
    }

    // ---Satz -> BoW-Vector---
    std::vector<double> encode(const std::string& sentence) const {
        std::vector<double> vec(vocab_size, 0.0);
        for (const auto& w : split(sentence)) {
            auto it = word_to_id.find(w);
            if (it != word_to_id.end()) vec[it->second] = 1.0;
        }
        return vec;
    }

    private:
        static std::vector<std::string> split(const std::string& s) {
            std::string clean;
            for (unsigned char c : s) {
                if (std::isalpha(c) || std::isspace(c)) clean += (char)std::tolower(c);
                else clean += ' ';
            }
            std::vector<std::string> words;
            std::istringstream iss(clean);
            std::string w;
            while (iss >> w) words.push_back(w);
            return words;
        }
};