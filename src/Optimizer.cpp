#include "Optimizer.h"
#include <cmath>

void SGD::update(
    Eigen::MatrixXd& W,
    Eigen::VectorXd& b,
    const Eigen::MatrixXd& dW,
    const Eigen::VectorXd& db,
    double learning_rate)
{
    W -= learning_rate * dW;
    b -= learning_rate * db;
}

Adam::Adam(double beta1, double beta2, double epsilon)
    : beta1(beta1), beta2(beta2), epsilon(epsilon), t(0)
{
}

void Adam::update(
    Eigen::MatrixXd& W,
    Eigen::VectorXd& b,
    const Eigen::MatrixXd& dW,
    const Eigen::VectorXd& db,
    double learning_rate)
{
    t++;

    // Lazy initialization of moment buffers on first update
    if (m_W.rows() != W.rows() || m_W.cols() != W.cols()) {
        m_W = Eigen::MatrixXd::Zero(W.rows(), W.cols());
        v_W = Eigen::MatrixXd::Zero(W.rows(), W.cols());
        m_b = Eigen::VectorXd::Zero(b.size());
        v_b = Eigen::VectorXd::Zero(b.size());
    }

    // Update biased first moment estimate
    m_W = beta1 * m_W + (1.0 - beta1) * dW;
    m_b = beta1 * m_b + (1.0 - beta1) * db;

    // Update biased second moment estimate
    v_W = beta2 * v_W + (1.0 - beta2) * dW.array().square().matrix();
    v_b = beta2 * v_b + (1.0 - beta2) * db.array().square().matrix();

    // Compute bias-corrected first and second moment estimates
    double beta1_t = std::pow(beta1, t);
    double beta2_t = std::pow(beta2, t);
    double correction1 = 1.0 - beta1_t;
    double correction2 = 1.0 - beta2_t;

    Eigen::MatrixXd m_W_hat = m_W / correction1;
    Eigen::MatrixXd v_W_hat = v_W / correction2;
    Eigen::VectorXd m_b_hat = m_b / correction1;
    Eigen::VectorXd v_b_hat = v_b / correction2;

    // Apply update to parameters
    W.array() -= (learning_rate * m_W_hat.array()) / (v_W_hat.array().sqrt() + epsilon);
    b.array() -= (learning_rate * m_b_hat.array()) / (v_b_hat.array().sqrt() + epsilon);
}