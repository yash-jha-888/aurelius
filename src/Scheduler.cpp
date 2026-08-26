#include "Scheduler.h"
#include <cmath>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

// ConstantLR
double ConstantLR::get_lr(int /*epoch*/, double base_lr, double /*current_val_loss*/)
{
    return base_lr;
}

std::unique_ptr<LRScheduler> ConstantLR::clone() const
{
    return std::make_unique<ConstantLR>(*this);
}

// StepLR
StepLR::StepLR(int step_size, double gamma)
    : step_size(step_size > 0 ? step_size : 1), gamma(gamma)
{
}

double StepLR::get_lr(int epoch, double base_lr, double /*current_val_loss*/)
{
    int steps = epoch / step_size;
    return base_lr * std::pow(gamma, steps);
}

std::unique_ptr<LRScheduler> StepLR::clone() const
{
    return std::make_unique<StepLR>(*this);
}

// ExponentialLR
ExponentialLR::ExponentialLR(double gamma)
    : gamma(gamma)
{
}

double ExponentialLR::get_lr(int epoch, double base_lr, double /*current_val_loss*/)
{
    return base_lr * std::pow(gamma, epoch);
}

std::unique_ptr<LRScheduler> ExponentialLR::clone() const
{
    return std::make_unique<ExponentialLR>(*this);
}

// CosineAnnealingLR
CosineAnnealingLR::CosineAnnealingLR(int T_max, double eta_min)
    : T_max(T_max > 0 ? T_max : 1), eta_min(eta_min)
{
}

double CosineAnnealingLR::get_lr(int epoch, double base_lr, double /*current_val_loss*/)
{
    if (epoch >= T_max)
    {
        return eta_min;
    }
    return eta_min + 0.5 * (base_lr - eta_min) * (1.0 + std::cos(static_cast<double>(epoch) / T_max * M_PI));
}

std::unique_ptr<LRScheduler> CosineAnnealingLR::clone() const
{
    return std::make_unique<CosineAnnealingLR>(*this);
}

// ReduceLROnPlateau
ReduceLROnPlateau::ReduceLROnPlateau(double factor, int patience, double min_delta, double min_lr)
    : factor(factor), patience(patience), min_delta(min_delta), min_lr(min_lr),
      best_loss(std::numeric_limits<double>::infinity()), bad_epochs(0), current_lr_scale(1.0)
{
}

double ReduceLROnPlateau::get_lr(int epoch, double base_lr, double current_val_loss)
{
    if (epoch == 0)
    {
        best_loss = current_val_loss;
        bad_epochs = 0;
        return base_lr;
    }

    if (current_val_loss < best_loss - min_delta)
    {
        best_loss = current_val_loss;
        bad_epochs = 0;
    }
    else
    {
        bad_epochs++;
        if (bad_epochs >= patience)
        {
            current_lr_scale *= factor;
            bad_epochs = 0;
        }
    }

    double new_lr = base_lr * current_lr_scale;
    return std::max(new_lr, min_lr);
}

std::unique_ptr<LRScheduler> ReduceLROnPlateau::clone() const
{
    return std::make_unique<ReduceLROnPlateau>(*this);
}
