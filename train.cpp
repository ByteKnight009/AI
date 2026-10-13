#include "bigram_helpers.h"
#include<numeric>

int main()
{
    std::vector<std::string> names = load_names("names.txt");
    std::vector<std::string> padded_names = add_tokens(names, '.');

    std::unordered_map<char, int> stoi = stoi_mapping();
    auto in_out = mapping_input_output(padded_names, stoi);
    std::vector<int> xs = in_out.first;
    std::vector<int> ys = in_out.second;
    std::cout << "Training on " << xs.size() << " bigrams" << std::endl;

    MLP mlp({27, 27, 27});
    double lr = 0.05;
    int epochs = 3;

    std::vector<size_t> order(xs.size());
    std::iota(order.begin(), order.end(), 0);
    std::mt19937 shuffle_gen(42);

    for (int e = 0; e < epochs; e++)
    {
        std::shuffle(order.begin(), order.end(), shuffle_gen);
        double total_loss = 0.0;

        for (size_t k = 0; k < order.size(); k++)
        {
            size_t j = order[k];

            std::vector<double> logits = mlp.forward(encode(xs[j]));
            std::vector<double> probs = softmax(logits);
            total_loss += -std::log(std::max(probs[ys[j]], 1e-12));

            std::vector<double> grad = probs;
            grad[ys[j]] -= 1.0;

            mlp.backward(grad);
            mlp.update(lr);
        }
        std::cout << "Epoch " << e << " | Loss: " << total_loss / xs.size() << std::endl;
    }

    if (mlp.save("model_weights.txt"))
    {
        std::cout << "Saved model to bigram_model.txt" << std::endl;
    }
    else
    {
        std::cerr << "Error: could not save model" << std::endl;
    }
    return 0;
}