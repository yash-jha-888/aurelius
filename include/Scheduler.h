#pragma once

#include <memory>
#include <string>
#include <cmath>
#include <limits>

class LRScheduler
{
public:
    virtual ~LRScheduler() = default;
    virtual double get_lr(int epoch, double base_lr, double current_val_loss = 0.0) = 0;
    virtual std::unique_ptr<LRScheduler> clone() const = 0;
    virtual std::string get_name() const = 0;
};

class ConstantLR : public LRScheduler
{
public:
    double get_lr(int epoch, double base_lr, double current_val_loss = 0.0) override;
    std::unique_ptr<LRScheduler> clone() const override;
    std::string get_name() const override { return "ConstantLR"; }
};

class StepLR : public LRScheduler
{
private:
    int step_size;
    double gamma;

public:
    StepLR(int step_size, double gamma = 0.1);
    double get_lr(int epoch, double base_lr, double current_val_loss = 0.0) override;
    std::unique_ptr<LRScheduler> clone() const override;
    std::string get_name() const override { return "StepLR"; }
};

class ExponentialLR : public LRScheduler
{
private:
    double gamma;

public:
    ExponentialLR(double gamma = 0.95);
    double get_lr(int epoch, double base_lr, double current_val_loss = 0.0) override;
    std::unique_ptr<LRScheduler> clone() const override;
    std::string get_name() const override { return "ExponentialLR"; }
};

class CosineAnnealingLR : public LRScheduler
{
private:
    int T_max;
    double eta_min;

public:
    CosineAnnealingLR(int T_max, double eta_min = 0.0);
    double get_lr(int epoch, double base_lr, double current_val_loss = 0.0) override;
    std::unique_ptr<LRScheduler> clone() const override;
    std::string get_name() const override { return "CosineAnnealingLR"; }
};

class ReduceLROnPlateau : public LRScheduler
{
private:
    double factor;
    int patience;
    double min_delta;
    double min_lr;
    double best_loss;
    int bad_epochs;
    double current_lr_scale;

public:
    ReduceLROnPlateau(double factor = 0.5, int patience = 2, double min_delta = 1e-4, double min_lr = 1e-6);
    double get_lr(int epoch, double base_lr, double current_val_loss = 0.0) override;
    std::unique_ptr<LRScheduler> clone() const override;
    std::string get_name() const override { return "ReduceLROnPlateau"; }
};
