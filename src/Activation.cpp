#include "Activation.h"
#include <cmath>


// ReLU


Eigen::MatrixXd ReLU::forward(const Eigen::MatrixXd& Z) const
{
    return Z.unaryExpr([](double z)
    {
        return z > 0.0 ? z : 0.0;
    });
}

Eigen::MatrixXd ReLU::derivative(const Eigen::MatrixXd& Z) const
{
    return (Z.array() > 0.0).cast<double>();
}


// LeakyReLU


Eigen::MatrixXd LeakyReLU::forward(const Eigen::MatrixXd& Z) const
{
    return Z.unaryExpr([](double z)
    {
        return z > 0.0 ? z : 0.01 * z;
    });
}

Eigen::MatrixXd LeakyReLU::derivative(const Eigen::MatrixXd& Z) const
{
    return Z.unaryExpr([](double z)
    {
        return z > 0.0 ? 1.0 : 0.01;
    });
}

// GELU


Eigen::MatrixXd GELU::forward(const Eigen::MatrixXd& Z) const
{
    constexpr double inv_sqrt2 = 0.70710678118654752440;
    return Z.unaryExpr([inv_sqrt2](double z)
    {
        return 0.5 * z * (1.0 + std::erf(z * inv_sqrt2));
    });
}

Eigen::MatrixXd GELU::derivative(const Eigen::MatrixXd& Z) const
{
    constexpr double inv_sqrt2 = 0.70710678118654752440;
    constexpr double inv_sqrt_2pi = 0.39894228040143267794;
    return Z.unaryExpr([inv_sqrt2, inv_sqrt_2pi](double z)
    {
        double cdf = 0.5 * (1.0 + std::erf(z * inv_sqrt2));
        double pdf = inv_sqrt_2pi * std::exp(-0.5 * z * z);
        return cdf + z * pdf;
    });
}


// Softmax


Eigen::MatrixXd softmax(const Eigen::MatrixXd& Z)
{
    Eigen::VectorXd rowMax = Z.rowwise().maxCoeff();

    Eigen::MatrixXd shiftedZ = Z.colwise() - rowMax;

    Eigen::MatrixXd expZ = shiftedZ.array().exp();

    Eigen::VectorXd rowSum = expZ.rowwise().sum();

    Eigen::MatrixXd probs =
        expZ.array().colwise() / rowSum.array();

    return probs;
}