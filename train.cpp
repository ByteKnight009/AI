#include "bigram_helpers.h"
#include "Embedding.h"
#include <numeric>

int main()
{
    std::vector<std::string> names = load_names("names.txt");
    std::vector<std::string> padded_names = add_tokens(names, '.');

    std::unordered_map<char, int> stoi = stoi_mapping();
    auto in_out = create_data_set(padded_names, stoi, BLOCK);
    std::vector<std::vector<int>> xs = in_out.first;
    std::vector<int> ys = in_out.second;
    std::cout << "Training on " << xs.size() << " examples" << std::endl;

    Embedding emb(VOCAB, DIM);
    MLP mlp({BLOCK * DIM, HIDDEN, VOCAB}, "Tanh");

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

            // forward
            std::vector<double> e_out = emb.forward(xs[j]);
            std::vector<double> logits = mlp.forward(e_out);
            std::vector<double> probs = softmax(logits);
            total_loss += -std::log(std::max(probs[ys[j]], 1e-12));

            // gradient of the loss w.r.t. the logits
            std::vector<double> grad = probs;
            grad[ys[j]] -= 1.0;

            // backward
            std::vector<double> grad_emb = mlp.backward(grad);
            emb.backward(grad_emb);

            // update
            mlp.update(lr);
            emb.update(lr);

            if ((k + 1) % 50000 == 0)
                std::cout << "  epoch " << e << " | " << k + 1 << " examples | avg loss so far: "
                          << total_loss / (k + 1) << std::endl;
        }
        std::cout << "Epoch " << e << " | Loss: " << total_loss / xs.size() << std::endl;
    }

    // save both parts
    std::ofstream emb_out("embedding.txt");
    emb_out << std::setprecision(17);
    emb.save(emb_out);
    emb_out.close();

    if (mlp.save("mlp_weights.txt") && emb_out)
        std::cout << "Saved embedding.txt and mlp_weights.txt" << std::endl;
    else
        std::cerr << "Error: could not save model" << std::endl;

    return 0;
}