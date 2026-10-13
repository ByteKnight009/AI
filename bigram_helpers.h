#pragma once
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
#include <unordered_map>
#include <algorithm>
#include "MLP.h"
#include <cmath>
#include <random>

std::unordered_map<std::string, int> count_bigrams(const std::vector<std::string> &padded_names)
{
    std::unordered_map<std::string, int> counts;
    for (const std::string &name : padded_names)
    {
        for (size_t i = 0; i + 1 < name.size(); i++)
        {
            std::string key = name.substr(i, 2);
            counts[key]++;
        }
    }
    return counts;
}

std::vector<std::string> load_names(const std::string &input_file)
{
    std::vector<std::string> names;
    std::ifstream file(input_file);
    if (!file)
    {
        std::cerr << "Error: could not open file: " << input_file << std::endl;
        return names;
    }
    std::string line;
    while (std::getline(file, line))
    {
        if (!line.empty() && line.back() == '\r')
        {
            line.pop_back();
        }
        if (line.empty())
        {
            continue;
        }
        names.push_back(line);
    }
    return names;
}

std::vector<std::string> add_tokens(const std::vector<std::string> &names, const char token)
{
    std::vector<std::string> result;
    result.reserve(names.size());

    for (int i = 0; i < names.size(); i++)
    {
        result.push_back(token + names[i] + token);
    }
    return result;
}

std::unordered_map<char, int> stoi_mapping()
{
    std::unordered_map<char, int> stoi;
    stoi['.'] = 0;
    for (int i = 1; i < 27; i++)
    {
        stoi['a' + i - 1] = i;
    }
    return stoi;
}
std::vector<char> itos_mapping()
{
    std::vector<char> itos(27);
    itos[0] = '.';
    for (int i = 1; i < 27; i++)
    {
        itos[i] = 'a' + i - 1;
    }
    return itos;
}

std::pair<std::vector<int>, std::vector<int>> mapping_input_output(const std::vector<std::string> &padded_names, const std::unordered_map<char, int> &stoi)
{
    std::vector<int> xs, ys;

    for (size_t i = 0; i < padded_names.size(); i++)
    {
        for (size_t j = 0; j + 1 < padded_names[i].size(); j++)
        {
            int x = stoi.at(padded_names[i][j]);
            int y = stoi.at(padded_names[i][j + 1]);
            xs.push_back(x);
            ys.push_back(y);
        }
    }
    return {xs, ys};
}

std::vector<double> encode(const int num)
{
    std::vector<double> X(27, 0);
    X[num] = 1;
    return X;
}

std::vector<double> softmax(const std::vector<double> &logits)
{
    double max_logit = *std::max_element(logits.begin(), logits.end());

    std::vector<double> probs(logits.size());
    double sum = 0.0;
    for (size_t i = 0; i < logits.size(); i++)
    {
        probs[i] = std::exp(logits[i] - max_logit);
        sum += probs[i];
    }
    for (size_t i = 0; i < probs.size(); i++)
    {
        probs[i] /= sum;
    }
    return probs;
}

std::string generate_name(MLP &mlp, const std::vector<char> &itos, std::mt19937 &gen)
{
    std::string name;
    int ix = 0;
    while (true)
    {
        std::vector<double> logits = mlp.forward(encode(ix));
        std::vector<double> probs = softmax(logits);

        std::discrete_distribution<int> dist(probs.begin(), probs.end());
        ix = dist(gen);

        if (ix == 0)
        {
            break;
        }
        name += itos[ix];

        if (name.size() > 30) // safety stop
        {
            break;
        }
    }
    return name;
}

