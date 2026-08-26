#include <iostream>
#include <Eigen/Dense>
#include <memory>
#include <filesystem>
#include "DenseLayer.h"
#include "Activation.h"
#include "Loss.h"
#include "Model.h"
#include "Dataset.h"
#include "Logger.h"
#include "Scheduler.h"

int main()
{
    // Load the MNIST dataset
    std::string data_dir = std::string(PROJECT_ROOT) + "/data/mnist/";
    Eigen::MatrixXd X = load_images(data_dir + "train-images-idx3-ubyte");
    Eigen::MatrixXd Y = load_labels(data_dir + "train-labels-idx1-ubyte");
    Eigen::MatrixXd X_test = load_images(data_dir + "t10k-images-idx3-ubyte");
    Eigen::MatrixXd Y_test = load_labels(data_dir + "t10k-labels-idx1-ubyte");

    int random_state = 42;
    DataSplit data = train_val_split(X, Y, 0.1, random_state);

    std::cout << "=== Dataset Info ===\n";
    std::cout << "Train samples:      " << data.X_a.rows() << '\n';
    std::cout << "Validation samples: " << data.X_b.rows() << '\n';
    std::cout << "Test samples:       " << X_test.rows() << '\n';
    std::cout << "Input features:     " << X.cols() << '\n';
    std::cout << "Classes:            " << Y.cols() << "\n\n";

    std::vector<int> architecture = {784, 128, 64, 10};

    // Instantiate model with GELU activation, He initialization, and Adam optimizer
    Model model(
        architecture,
        std::make_unique<GELU>(),
        std::make_unique<HeInitializer>(),
        std::make_unique<Adam>()
    );

    // Hyperparameters and Training Configuration
    TrainConfig train_config;
    train_config.epochs = 40;
    train_config.batch_size = 64;
    train_config.learning_rate = 0.001;
    train_config.patience = 5;
    train_config.min_delta = 1e-4;
    train_config.dropout_rate = 0.1;
    train_config.l2_lambda = 1e-4;
    train_config.random_seed = random_state;
    train_config.shuffle = true;

    // Learning Rate Scheduler: Cosine Annealing
    auto scheduler = std::make_unique<CosineAnnealingLR>(train_config.epochs, 1e-4);

    // Experiment Logger
    std::filesystem::path log_directory = std::filesystem::path(PROJECT_ROOT) / "logs";
    Logger logger(log_directory);

    RunConfig run_config{
        architecture,
        "GELU",
        "HeInitializer",
        "Adam",
        scheduler->get_name(),
        train_config.learning_rate,
        train_config.dropout_rate,
        train_config.l2_lambda,
        train_config.batch_size,
        train_config.epochs,
        train_config.patience,
        train_config.random_seed
    };

    logger.write_run_config(run_config);

    // Train the model
    std::cout << "=== Training Model ===\n";
    TrainingHistory history = model.train(
        data.X_a,
        data.Y_a,
        data.X_b,
        data.Y_b,
        train_config,
        scheduler.get(),
        &logger
    );

    // Test Set Evaluation
    std::cout << "\n=== Test Set Evaluation ===\n";
    EvaluationResult test_res = model.evaluate(X_test, Y_test);

    std::cout << "Test Loss:     " << test_res.loss << '\n';
    std::cout << "Test Accuracy: " << test_res.accuracy * 100.0 << "%\n";

    return 0;
}
