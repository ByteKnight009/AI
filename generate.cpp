#include "bigram_helpers.h"

int main()
{
    std::vector<char> itos = itos_mapping();

    MLP mlp({27, 27,27});
    if (!mlp.load("model_weights.txt"))
    {
        std::cerr << "Could not load bigram_model.txt. Run train first." << std::endl;
        return 1;
    }

    std::mt19937 gen(std::random_device{}());
    for (int i = 0; i < 10; i++)
    {
        std::cout << generate_name(mlp, itos, gen) << std::endl;
    }

    return 0;
}