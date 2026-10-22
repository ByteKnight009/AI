#include "bigram_helpers.h"
#include "embedding.h"
#include <chrono>

int main()
{
    std::vector<char> itos = itos_mapping();

    Embedding emb(VOCAB, DIM);
    MLP mlp({BLOCK * DIM, HIDDEN, VOCAB}, "Tanh");

    std::ifstream emb_in("embedding.txt");
    if (!emb_in)
    {
        std::cerr << "embedding.txt not found. Run train first." << std::endl;
        return 1;
    }
    if (!emb.load(emb_in))
    {
        std::cerr << "embedding.txt doesn't match VOCAB/DIM. Retrain." << std::endl;
        return 1;
    }
    if (!mlp.load("mlp_weights.txt"))
    {
        std::cerr << "Could not load mlp_weights.txt (missing, or topology changed). Retrain." << std::endl;
        return 1;
    }

    std::mt19937 gen(static_cast<unsigned>(std::chrono::steady_clock::now().time_since_epoch().count()));
    for (int i = 0; i < 10; i++)
        std::cout << generate_name(emb, mlp, itos, gen) << std::endl;

    return 0;
}