// # pragma once
// #include"embedding.h"
// #include"MLP.h"

// class Language_Model
// {
//     Embedding emb;
//     MLP mlp;

// public:
//     Language_Model(int vocab, int dim, int block, int hidden)
//     {
//         emb=Embedding(vocab, dim);
//         mlp=MLP({block * dim, hidden, vocab}, "Tanh");
//     }

//     std::vector<double> forward(const std::vector<int> &ctx)
//     {
//         return mlp.forward(emb.forward(ctx));
//     }

//     void backward(const std::vector<double> &grad_logits)
//     {
//         emb.backward(mlp.backward(grad_logits));
//     }

//     void update(double lr)
//     {
//         emb.update(lr);
//         mlp.update(lr);
//     }

//     bool save(const std::string &f) const
//     {
//         std::ofstream out(f + ".emb");
//         if (!out) return false;
//         out << std::setprecision(17);
//         emb.save(out);
//         return mlp.save(f);
//     }

//     bool load(const std::string &f)
//     {
//         std::ifstream in(f + ".emb");
//         if (!in || !emb.load(in)) return false;
//         return mlp.load(f);
//     }
// };