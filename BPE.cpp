#include <iostream>
#include <vector>
#include <string>
#include <map>
#include <list>
#include <algorithm>

using namespace std;

struct Word {
    list<string> tokens;
    int frequency;
};

typedef pair<string, string> TokenPair;

class BPE {
private:
    vector<Word> corpus;
    map<TokenPair, int> pair_frequencies;

    void initialize_frequencies() {
        for (const auto& word : corpus) {
            if (word.tokens.size() < 2) continue;
            
            auto it = word.tokens.begin();
            auto next_it = it;
            next_it++;
            
            while (next_it != word.tokens.end()) {
                pair_frequencies[{*it, *next_it}] += word.frequency;
                it++;
                next_it++;
            }
        }
    }

public:
    BPE(const map<string, int>& vocab) {
        for (const auto& [raw_word, freq] : vocab) {
            Word w;
            w.frequency = freq;
            // Split word into characters and append </w>
            for (char c : raw_word) {
                w.tokens.push_back(string(1, c));
            }
            w.tokens.push_back("</w>");
            corpus.push_back(w);
        }
        initialize_frequencies();
    }

    // Perform k merge iterations
    void train(int iterations) {
        for (int i = 0; i < iterations; i++) {
            if (pair_frequencies.empty()) break;

            // 1. Find the most frequent pair
            auto best_pair_it = max_element(
                pair_frequencies.begin(), pair_frequencies.end(),
                [](const pair<TokenPair, int>& a, const pair<TokenPair, int>& b) {
                    return a.second < b.second;
                }
            );

            TokenPair best_pair = best_pair_it->first;
            string merged_token = best_pair.first + best_pair.second;
            
            pair_frequencies.erase(best_pair_it);

            for (auto& word : corpus) {
                if (word.tokens.size() < 2) continue;

                auto it = word.tokens.begin();
                while (it != word.tokens.end()) {
                    auto next_it = it;
                    next_it++;

                    if (next_it == word.tokens.end()) break;

                    if (*it == best_pair.first && *next_it == best_pair.second) {
                        
                        if (it != word.tokens.begin()) {
                            auto prev_it = it;
                            prev_it--;
                            pair_frequencies[{*prev_it, *it}] -= word.frequency;
                        }

                        auto right_neighbor = next_it;
                        right_neighbor++;
                        if (right_neighbor != word.tokens.end()) {
                            pair_frequencies[{*next_it, *right_neighbor}] -= word.frequency;
                        }

                        *it = merged_token;          
                        word.tokens.erase(next_it);  

                        if (it != word.tokens.begin()) {
                            auto prev_it = it;
                            prev_it--;
                            pair_frequencies[{*prev_it, *it}] += word.frequency;
                        }

                        // E. Add newly created pair (right neighbor)
                        // Note: right_neighbor iterator is still valid after erase
                        if (right_neighbor != word.tokens.end()) {
                            pair_frequencies[{*it, *right_neighbor}] += word.frequency;
                        }
                    } else {
                        it++; // Only advance if no merge happened
                    }
                }
            }
        }
    }

    // Print the current state of the vocabulary
    void print_corpus() {
        for (const auto& word : corpus) {
            cout << "Freq: " << word.frequency << " | Tokens: ";
            for (const string& token : word.tokens) {
                cout << "[" << token << "] ";
            }
            cout << "\n";
        }
    }
};

int main() {
    // Mock dataset
    map<string, int> dataset = {
        {"lower", 5},
        {"lowest", 2},
        {"newer", 6},
        {"wider", 3}
    };

    BPE tokenizer(dataset);

    cout << "--- Before Training ---\n";
    tokenizer.print_corpus();

    // Perform 3 iterations of BPE
    tokenizer.train(3);

    cout << "\n--- After 3 Merges ---\n";
    tokenizer.print_corpus();

    return 0;
}