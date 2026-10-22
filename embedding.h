#pragma once
#include <iostream>
#include <vector>
#include <string>
#include <random>
#include <algorithm>

class Embedding
{
private:
    std::vector<std::vector<double>> embedding_vec;
    std::vector<std::vector<double>> del_embedding_vec;
    std::vector<int> fwd;
    int tokens;
    int dimensions;

public:
    Embedding(const int tokens, const int dimensions)
    {
        this->tokens = tokens;
        this->dimensions = dimensions;
        static std::mt19937 gen(42);
        std::uniform_real_distribution<double> dist(-1, 1);
        this->embedding_vec.assign(tokens, std::vector<double>(dimensions));
        this->del_embedding_vec.assign(tokens, std::vector<double>(dimensions, 0.0));
        for (int i = 0; i < tokens; ++i)
        {
            for (int j = 0; j < dimensions; ++j)
            {
                this->embedding_vec[i][j] = dist(gen);
            }
        }
    }
    std::vector<double> forward(const std::vector<int> &rows)
    {
        int ans_dimension = this->embedding_vec[0].size();
        std::vector<double> ans(rows.size() * ans_dimension);
        fwd = rows;
        for (int i = 0; i < rows.size(); i++)
        {
            for (int j = 0; j < this->embedding_vec[rows[i]].size(); j++)
            {
                ans[i * ans_dimension + j] = this->embedding_vec[rows[i]][j];
            }
        }
        return ans;
    }

    void backward(const std::vector<double> &del_in)
    {
        for (int i = 0; i < this->fwd.size(); i++)
        {
            for (int j = 0; j < this->embedding_vec[0].size(); j++)
            {
                this->del_embedding_vec[this->fwd[i]][j] += del_in[i * this->embedding_vec[0].size() + j];
            }
        }
    }

    void update(const double lr)
    {
        for (int i = 0; i < embedding_vec.size(); i++)
        {
            for (int j = 0; j < embedding_vec[0].size(); j++)
            {
                this->embedding_vec[i][j] = this->embedding_vec[i][j] - lr * this->del_embedding_vec[i][j];
            }
        }
        this->zero_grad();
    }
    void zero_grad()
    {
        for (int i = 0; i < this->del_embedding_vec.size(); i++)
        {
            for (int j = 0; j < this->del_embedding_vec[0].size(); j++)
            {
                this->del_embedding_vec[i][j] = 0.0;
            }
        }
    }

    void save(std::ostream &out) const
    {
        out << tokens << " " << dimensions << "\n";
        for (int i = 0; i < tokens; i++)
        {
            for (int j = 0; j < dimensions; j++)
            {
                out << embedding_vec[i][j] << " ";
            }
            out << "\n";
        }
    }

    bool load(std::istream &in)
    {
        int t, d;
        in >> t >> d;
        if (!in || t != tokens || d != dimensions)
        {
            return false;
        }
        for (int i = 0; i < tokens; i++)
        {
            for (int j = 0; j < dimensions; j++)
            {
                in >> embedding_vec[i][j];
            }
        }
        return static_cast<bool>(in);
    }
};