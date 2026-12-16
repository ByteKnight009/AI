#include <iostream>
#include <random>
#include <string>
#include <vector>
#include <algorithm>
#include <cmath>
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
};

class MLP
{
    std::vector<Dense_Layer> layers;

public:
    MLP(const std::vector<int> &topology)
    {
        for (int i = 0; i < topology.size() - 1; i++)
        {
            if (i < topology.size() - 2)
            {
                Dense_Layer l(topology[i], topology[i + 1], "Sigmoid");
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

    void backward(const std::vector<double> &grad_loss)
    {
        std::vector<double> current_grad = grad_loss;
        for (int i = layers.size() - 1; i >= 0; i--)
        {
            current_grad = layers[i].backward_pass(current_grad);
        }
    }
    void update(double lr)
    {
        for (int i = 0; i < layers.size(); i++)
        {
            layers[i].update(lr);
        }
    }
};

int main()
{
    MLP mlp({2, 4, 4, 1});

    std::vector<std::vector<double>> X = {{0.0, 0.0}, {0.0, 1.0}, {1.0, 0.0}, {1.0, 1.0}};

    std::vector<std::vector<double>> Y = {{0.0}, {1.0}, {1.0}, {0.0}};

    double lr = 0.05;
    int epochs = 10000;

    for (int epoch = 0; epoch < epochs; epoch++)
    {
        double epoch_loss = 0.0;
        for (int i = 0; i < X.size(); i++)
        {
            std::vector<double> pred = mlp.forward(X[i]);
            double diff = pred[0] - Y[i][0];
            epoch_loss += diff * diff;

            std::vector<double> grad_loss = {2 * diff};

            mlp.backward(grad_loss);
            mlp.update(lr);
        }
        if (epoch % 200 == 0)
        {
            std::cout << "Epoch " << epoch << " | Loss: " << epoch_loss / X.size() << std::endl;
        }
    }

    std::cout << "\nTrained Predictions:\n";
    for (size_t i = 0; i < X.size(); ++i)
    {
        auto pred = mlp.forward(X[i]);
        std::cout << X[i][0] << " ^ " << X[i][1] << " = " << pred[0] << " (Target: " << Y[i][0] << ")\n";
    }

    return 0;
}