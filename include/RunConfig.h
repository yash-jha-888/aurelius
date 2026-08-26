#pragma once

#include <string>
#include <vector>

struct RunConfig
{
    std::vector<int> architecture;

    std::string activation;
    std::string initializer;
    std::string optimizer;
    std::string scheduler = "ConstantLR";

    double learning_rate = 0.001;
    double dropout_rate = 0.0;
    double l2_lambda = 0.0;

    int batch_size = 64;
    int epochs = 40;
    int patience = 5;

    int random_seed = 42;
};