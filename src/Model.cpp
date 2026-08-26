#include "Model.h"
#include "Dataset.h"
#include <random>
#include <chrono>
#include <iostream>
#include <limits>

Model::Model(
    const std::vector<int>& sizes,
    std::unique_ptr<Activation> act,
    std::unique_ptr<Initializer> init,
    std::unique_ptr<Optimizer> opt
)
    : activation(std::move(act)), initializer(std::move(init))
{
    for (size_t i = 0; i < sizes.size() - 1; i++)
    {
        layers.emplace_back(sizes[i], sizes[i + 1], *initializer);
        if (opt)
        {
            optimizers.push_back(opt->clone());
        }
    }
    if (sizes.size() > 1)
    {
        dropout_masks.resize(sizes.size() - 1);
    }
}

Model::Model(const Model& other)
    : layers(other.layers),
      activation(other.activation ? other.activation->clone() : nullptr),
      initializer(other.initializer ? other.initializer->clone() : nullptr),
      dropout_rate(other.dropout_rate),
      l2_lambda(other.l2_lambda),
      is_training(other.is_training),
      dropout_masks(other.dropout_masks)
{
    for (const auto& opt : other.optimizers)
    {
        optimizers.push_back(opt ? opt->clone() : nullptr);
    }
}

Model& Model::operator=(const Model& other)
{
    if (this == &other)
    {
        return *this;
    }

    layers = other.layers;
    initializer = other.initializer ? other.initializer->clone() : nullptr;
    activation = other.activation ? other.activation->clone() : nullptr;
    
    dropout_rate = other.dropout_rate;
    l2_lambda = other.l2_lambda;
    is_training = other.is_training;
    dropout_masks = other.dropout_masks;

    optimizers.clear();
    for (const auto& opt : other.optimizers)
    {
        optimizers.push_back(opt ? opt->clone() : nullptr);
    }

    return *this;
}

Eigen::MatrixXd Model::forward(const Eigen::MatrixXd& X) {
    static std::mt19937 rng(std::random_device{}());
    Eigen::MatrixXd current = X;
    for (size_t i = 0; i < layers.size(); i++) {
        current = layers[i].forward(current);         
        if (i < layers.size() - 1) {
            current = activation->forward(current);
            if (dropout_rate > 0.0 && is_training) {
                std::bernoulli_distribution dist(1.0 - dropout_rate);
                Eigen::MatrixXd mask(current.rows(), current.cols());
                for (int r = 0; r < current.rows(); ++r) {
                    for (int c = 0; c < current.cols(); ++c) {
                        mask(r, c) = dist(rng) ? 1.0 : 0.0;
                    }
                }
                current = (current.array() * mask.array() / (1.0 - dropout_rate)).matrix();
                if (i >= dropout_masks.size()) {
                    dropout_masks.resize(layers.size());
                }
                dropout_masks[i] = mask;
            }
        }
    }
    return current;
}

void Model::backward(const Eigen::MatrixXd& output_delta)
{
     Eigen::MatrixXd delta = output_delta;
     for (int i = static_cast<int>(layers.size()) - 1; i >= 0; i--) {
         if (i < static_cast<int>(layers.size()) - 1) {
             Eigen::MatrixXd mask =
             activation->derivative(layers[i].cached_Z);

             delta =
             (delta * layers[i + 1].W.transpose()).array()
             *
             mask.array();  

             if (dropout_rate > 0.0 && is_training && i < static_cast<int>(dropout_masks.size())
                 && dropout_masks[i].rows() == delta.rows() && dropout_masks[i].cols() == delta.cols()) {
                 delta = (delta.array() * dropout_masks[i].array() / (1.0 - dropout_rate)).matrix();
             }
         }
         layers[i].gradW = layers[i].cached_input.transpose() * delta;
         if (l2_lambda > 0.0) {
             layers[i].gradW += l2_lambda * layers[i].W;
         }
         layers[i].gradb = delta.colwise().sum();
     }
}

double Model::compute_l2_loss() const
{
    if (l2_lambda <= 0.0) return 0.0;
    double sum_sq = 0.0;
    for (const auto& layer : layers) {
        sum_sq += layer.W.squaredNorm();
    }
    return 0.5 * l2_lambda * sum_sq;
}

void Model::update(double learning_rate)
{
    for (size_t i = 0; i < layers.size(); i++)
    {
        if (i < optimizers.size() && optimizers[i])
        {
            optimizers[i]->update(
                layers[i].W,
                layers[i].b,
                layers[i].gradW,
                layers[i].gradb,
                learning_rate
            );
        }
    }
}

TrainingHistory Model::train(
    const Eigen::MatrixXd& X_train,
    const Eigen::MatrixXd& Y_train,
    const Eigen::MatrixXd& X_val,
    const Eigen::MatrixXd& Y_val,
    const TrainConfig& config,
    LRScheduler* scheduler,
    Logger* logger
)
{
    dropout_rate = config.dropout_rate;
    l2_lambda = config.l2_lambda;

    Model best_model = *this;
    double best_val_loss = std::numeric_limits<double>::infinity();
    double best_val_acc = 0.0;
    int best_epoch = 0;
    int patience_counter = 0;
    int stopped_epoch = config.epochs;

    TrainingHistory history;
    history.best_val_loss = best_val_loss;
    history.best_val_accuracy = 0.0;
    history.best_epoch = 0;
    history.stopped_epoch = config.epochs;

    int num_samples = static_cast<int>(X_train.rows());
    int batch_size = config.batch_size;

    for (int epoch = 0; epoch < config.epochs; epoch++)
    {
        auto start_time = std::chrono::high_resolution_clock::now();

        // Compute current learning rate
        double current_lr = config.learning_rate;
        if (scheduler)
        {
            double val_loss_prev = history.metrics.empty() ? 0.0 : history.metrics.back().val_loss;
            current_lr = scheduler->get_lr(epoch, config.learning_rate, val_loss_prev);
        }

        // Shuffle dataset per epoch if configured
        Eigen::MatrixXd X_curr = X_train;
        Eigen::MatrixXd Y_curr = Y_train;
        if (config.shuffle)
        {
            ShuffledData shuffled = shuffle_data(X_train, Y_train, config.random_seed + epoch);
            X_curr = std::move(shuffled.X);
            Y_curr = std::move(shuffled.Y);
        }

        train();
        double epoch_loss = 0.0;
        double epoch_acc = 0.0;
        int num_batches = 0;

        for (int start = 0; start + batch_size <= num_samples; start += batch_size)
        {
            Eigen::MatrixXd X_batch = X_curr.middleRows(start, batch_size);
            Eigen::MatrixXd Y_batch = Y_curr.middleRows(start, batch_size);

            Eigen::MatrixXd logits = forward(X_batch);
            Eigen::MatrixXd probs = softmax(logits);

            double acc = accuracy(probs, Y_batch);
            double loss = cross_entropy(probs, Y_batch) + compute_l2_loss();
            Eigen::MatrixXd delta = softmax_cross_entropy_delta(probs, Y_batch);

            backward(delta);
            update(current_lr);

            epoch_loss += loss;
            epoch_acc += acc;
            num_batches++;
        }

        double avg_train_loss = (num_batches > 0) ? (epoch_loss / num_batches) : 0.0;
        double avg_train_acc = (num_batches > 0) ? (epoch_acc / num_batches) : 0.0;

        // Validation evaluation
        EvaluationResult val_res = evaluate(X_val, Y_val);

        if (val_res.loss < best_val_loss - config.min_delta)
        {
            best_val_loss = val_res.loss;
            best_val_acc = val_res.accuracy;
            best_epoch = epoch;
            patience_counter = 0;
            best_model = *this;
        }
        else
        {
            patience_counter++;
        }

        auto end_time = std::chrono::high_resolution_clock::now();
        long long epoch_time_ms = std::chrono::duration_cast<std::chrono::milliseconds>(end_time - start_time).count();

        EpochMetrics metrics{
            epoch,
            avg_train_loss,
            avg_train_acc,
            val_res.loss,
            val_res.accuracy,
            current_lr,
            epoch_time_ms
        };

        history.metrics.push_back(metrics);

        if (logger)
        {
            logger->log_epoch(metrics);
        }

        if (patience_counter >= config.patience)
        {
            std::cout << "\nEarly stopping at epoch " << epoch << "\n";
            std::cout << "Best validation loss = " << best_val_loss << "\n";
            stopped_epoch = epoch + 1;
            break;
        }
    }

    *this = best_model;
    std::cout << "Restored best checkpoint (epoch " << best_epoch << ").\n";

    history.best_val_loss = best_val_loss;
    history.best_val_accuracy = best_val_acc;
    history.best_epoch = best_epoch;
    history.stopped_epoch = stopped_epoch;

    return history;
}

EvaluationResult Model::evaluate(const Eigen::MatrixXd& X, const Eigen::MatrixXd& Y)
{
    bool prev_mode = is_training;
    eval();
    Eigen::MatrixXd logits = forward(X);
    Eigen::MatrixXd probs = softmax(logits);
    double loss = cross_entropy(probs, Y) + compute_l2_loss();
    double acc = accuracy(probs, Y);
    set_training(prev_mode);
    return EvaluationResult{loss, acc};
}

Eigen::MatrixXd Model::predict(const Eigen::MatrixXd& X)
{
    bool prev_mode = is_training;
    eval();
    Eigen::MatrixXd logits = forward(X);
    Eigen::MatrixXd probs = softmax(logits);
    set_training(prev_mode);
    return probs;
}