#pragma once

#include <Eigen/Dense>
#include <memory>


class Optimizer
{
public:
    virtual void update(
        Eigen::MatrixXd& W,
        Eigen::VectorXd& b,
        const Eigen::MatrixXd& dW,
        const Eigen::VectorXd& db,
        double learning_rate) = 0;

    virtual std::unique_ptr<Optimizer> clone() const = 0;

    virtual ~Optimizer() = default;
};

class SGD : public Optimizer
{
public:
    void update(
        Eigen::MatrixXd& W,
        Eigen::VectorXd& b,
        const Eigen::MatrixXd& dW,
        const Eigen::VectorXd& db,
        double learning_rate) override;

    std::unique_ptr<Optimizer> clone() const override
    {
        return std::make_unique<SGD>(*this);
    }
};

class Adam : public Optimizer
{
private:
    double beta1;
    double beta2;
    double epsilon;
    int t;

    Eigen::MatrixXd m_W;
    Eigen::MatrixXd v_W;
    Eigen::VectorXd m_b;
    Eigen::VectorXd v_b;

public:
    Adam(double beta1 = 0.9, double beta2 = 0.999, double epsilon = 1e-8);

    void update(
        Eigen::MatrixXd& W,
        Eigen::VectorXd& b,
        const Eigen::MatrixXd& dW,
        const Eigen::VectorXd& db,
        double learning_rate) override;

    std::unique_ptr<Optimizer> clone() const override
    {
        return std::make_unique<Adam>(*this);
    }

    double get_beta1() const { return beta1; }
    double get_beta2() const { return beta2; }
    double get_epsilon() const { return epsilon; }
};