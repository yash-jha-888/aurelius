#pragma once
#include <vector>
#include <Eigen/Dense>
#include "DenseLayer.h"
#include <memory>
#include "Activation.h"
#include "Initializer.h"
#include "Optimizer.h"

#include "Loss.h"
#include "Logger.h"
#include "Scheduler.h"

struct TrainConfig
{
    int epochs = 40;
    int batch_size = 64;
    double learning_rate = 0.001;
    int patience = 5;
    double min_delta = 1e-4;
    double l2_lambda = 0.0;
    double dropout_rate = 0.0;
    int random_seed = 42;
    bool shuffle = true;
};

struct EvaluationResult
{
    double loss;
    double accuracy;
};

struct TrainingHistory
{
    std::vector<EpochMetrics> metrics;
    double best_val_loss;
    double best_val_accuracy;
    int best_epoch;
    int stopped_epoch;
};

class Model
{
private:
    std::vector<DenseLayer> layers;
    std::unique_ptr<Activation> activation;
    std::unique_ptr<Initializer> initializer;
    std::vector<std::unique_ptr<Optimizer>> optimizers;

    double dropout_rate = 0.0;
    double l2_lambda = 0.0;
    bool is_training = true;
    std::vector<Eigen::MatrixXd> dropout_masks;

public:
    Model(const std::vector<int>& sizes,
          std::unique_ptr<Activation> act,
          std::unique_ptr<Initializer> init,
          std::unique_ptr<Optimizer> opt
        );

    Model(const Model& other);

    Model& operator=(const Model& other);

    Eigen::MatrixXd forward(const Eigen::MatrixXd& X);
    
    void backward(const Eigen::MatrixXd& output_delta);
    
    void update(double learning_rate);

    void set_training(bool mode) { is_training = mode; }
    void train() { set_training(true); }
    void eval() { set_training(false); }
    bool get_training() const { return is_training; }

    void set_dropout_rate(double rate) { dropout_rate = rate; }
    double get_dropout_rate() const { return dropout_rate; }

    void set_l2_lambda(double lambda) { l2_lambda = lambda; }
    double get_l2_lambda() const { return l2_lambda; }

    double compute_l2_loss() const;

    TrainingHistory train(
        const Eigen::MatrixXd& X_train,
        const Eigen::MatrixXd& Y_train,
        const Eigen::MatrixXd& X_val,
        const Eigen::MatrixXd& Y_val,
        const TrainConfig& config,
        LRScheduler* scheduler = nullptr,
        Logger* logger = nullptr
    );

    EvaluationResult evaluate(
        const Eigen::MatrixXd& X,
        const Eigen::MatrixXd& Y
    );

    Eigen::MatrixXd predict(
        const Eigen::MatrixXd& X
    );

    const std::vector<DenseLayer>& get_layers() const { return layers; }
    std::vector<DenseLayer>& get_layers() { return layers; }
};