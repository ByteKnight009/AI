#pragma once
#include <iostream>
#include <random>
#include <string>
#include <vector>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>

class Dense_Layer
{
    int fan_in, fan_out;
    std::string activation_fn;
    std::vector<std::vector<double>> Weights;
    std::vector<double> bias;
    std::vector<double> input;
    std::vector<double> pre_activation_output;
    std::vector<std::vector<double>> del_Weights;
    std::vector<double> del_bias;

public:
    Dense_Layer(const int in_dimension, const int out_dimension, const std::string activation_type)
    {
        this->fan_in = in_dimension;
        this->fan_out = out_dimension;
        this->activation_fn = activation_type;

        static std::mt19937 gen(42);
        std::uniform_real_distribution<double> dist(-1, 1);

        Weights.assign(fan_in, std::vector<double>(fan_out));
        del_Weights.assign(fan_in, std::vector<double>(fan_out, 0.0));
        for (int i = 0; i < fan_in; ++i)
        {
            for (int j = 0; j < fan_out; ++j)
            {
                Weights[i][j] = dist(gen);
            }
        }

        del_bias.assign(fan_out, 0.0);
        bias.assign(fan_out, 0.0);
    }

    std::vector<double> forward_pass(const std::vector<double> &in_vec)
    {
        input = in_vec;
        pre_activation_output.resize(fan_out);
        for (int i = 0; i < fan_out; i++)
        {
            double pre_sum = bias[i];
            for (int j = 0; j < fan_in; j++)
            {
                pre_sum += (in_vec[j] * Weights[j][i]);
            }
            pre_activation_output[i] = pre_sum;
        }
        std::vector<double> post_activn_output = pre_activation_output;
        if (activation_fn == "ReLU")
        {
            for (int i = 0; i < fan_out; i++)
            {
                post_activn_output[i] = std::max(0.0, pre_activation_output[i]);
            }
        }
        else if (activation_fn == "Sigmoid")
        {
            for (int i = 0; i < fan_out; i++)
            {
                post_activn_output[i] = 1.0 / (1.0 + std::exp(-pre_activation_output[i]));
            }
        }
        else if (activation_fn == "Tanh")
        {
            for (int i = 0; i < fan_out; i++)
                post_activn_output[i] = std::tanh(pre_activation_output[i]);
        }
        return post_activn_output;
    }

    std::vector<double> backward_pass(const std::vector<double> &d_out)
    {
        std::vector<double> del = d_out;
        if (activation_fn == "ReLU")
        {
            for (int i = 0; i < fan_out; i++)
            {
                del[i] = d_out[i] * ((pre_activation_output[i] > 0.0) ? 1.0 : 0.0);
            }
        }
        else if (activation_fn == "Sigmoid")
        {
            for (int i = 0; i < fan_out; i++)
            {
                double a = 1.0 / (1.0 + std::exp(-pre_activation_output[i]));
                del[i] = d_out[i] * (a * (1.0 - a));
            }
        }
        else if (activation_fn == "Tanh")
        {
            for (int i = 0; i < fan_out; i++)
            {
                double a = std::tanh(pre_activation_output[i]);
                del[i] = d_out[i] * (1.0 - a * a);
            }
        }

        for (int i = 0; i < fan_out; i++)
        {
            del_bias[i] += del[i] * 1.0;
        }

        for (int i = 0; i < fan_in; i++)
        {
            for (int j = 0; j < fan_out; j++)
            {
                del_Weights[i][j] += input[i] * del[j];
            }
        }

        std::vector<double> del_out(fan_in, 0.0);
        for (int i = 0; i < fan_in; i++)
        {
            for (int j = 0; j < fan_out; j++)
            {
                del_out[i] += del[j] * Weights[i][j];
            }
        }

        return del_out;
    }

    void zero_grad()
    {
        for (int i = 0; i < this->del_Weights.size(); i++)
        {
            for (int j = 0; j < this->del_Weights[0].size(); j++)
            {
                this->del_Weights[i][j] = 0.0;
            }
        }
        for (int i = 0; i < this->del_bias.size(); i++)
        {
            this->del_bias[i] = 0.0;
        }
    }

    void update(double lr)
    {
        for (int i = 0; i < this->del_bias.size(); i++)
        {
            this->bias[i] = this->bias[i] - lr * this->del_bias[i];
        }

        for (int i = 0; i < this->del_Weights.size(); i++)
        {
            for (int j = 0; j < this->del_Weights[0].size(); j++)
            {
                this->Weights[i][j] = this->Weights[i][j] - lr * this->del_Weights[i][j];
            }
        }

        this->zero_grad();
    }

    void save(std::ostream &out) const
    {
        out << fan_in << " " << fan_out << "\n";
        for (int i = 0; i < fan_in; i++)
        {
            for (int j = 0; j < fan_out; j++)
                out << Weights[i][j] << " ";
            out << "\n";
        }
        for (int j = 0; j < fan_out; j++)
            out << bias[j] << " ";
        out << "\n";
    }

    bool load(std::istream &in)
    {
        int fi, fo;
        in >> fi >> fo;
        if (!in || fi != fan_in || fo != fan_out)
            return false;
        for (int i = 0; i < fan_in; i++)
            for (int j = 0; j < fan_out; j++)
                in >> Weights[i][j];
        for (int j = 0; j < fan_out; j++)
            in >> bias[j];
        return static_cast<bool>(in);
    }
};

class MLP
{
    std::vector<Dense_Layer> layers;

public:
    MLP(const std::vector<int> &topology,const std::string &hidden_act)
    {
        for (int i = 0; i < topology.size() - 1; i++)
        {
            if (i < topology.size() - 2)
            {
                Dense_Layer l(topology[i], topology[i + 1],hidden_act);
                layers.push_back(l);
            }
            else
            {
                Dense_Layer l(topology[i], topology[i + 1], "Linear");
                layers.push_back(l);
            }
        }
    }

    std::vector<double> forward(const std::vector<double> &x)
    {
        std::vector<double> current_signal = x;
        for (int i = 0; i < layers.size(); i++)
        {
            current_signal = layers[i].forward_pass(current_signal);
        }
        return current_signal;
    }
    std::vector<double> backward(const std::vector<double> &grad_loss)
    {
        std::vector<double> current_grad = grad_loss;
        for (int i = layers.size() - 1; i >= 0; i--)
        {
            current_grad = layers[i].backward_pass(current_grad);
        }
        return current_grad;
    }
    void update(double lr)
    {
        for (int i = 0; i < layers.size(); i++)
        {
            layers[i].update(lr);
        }
    }

    bool save(const std::string &filename) const
    {
        std::ofstream out(filename);
        if (!out)
        {
            return false;
        }
        out << std::setprecision(17);
        out << layers.size() << "\n";
        for (const auto &l : layers)
        {
            l.save(out);
        }
        return static_cast<bool>(out);
    }

    bool load(const std::string &filename)
    {
        std::ifstream in(filename);
        if (!in)
        {
            return false;
        }
        size_t n;
        in >> n;
        if (!in || n != layers.size())
        {
            return false;
        }
        for (auto &l : layers)
        {
            if (!l.load(in))
            {
                return false;
            }
        }
        return true;
    }
};
