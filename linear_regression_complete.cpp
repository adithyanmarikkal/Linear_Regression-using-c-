#include <iostream>
#include <vector>
#include <cmath>
#include <numeric>
#include <iomanip>

using namespace std;

class LinearRegression {
private:
    double slope;
    double intercept;
    double learning_rate;
    int iterations;
    vector<double> cost_history;
    
    double calculate_cost(const vector<double>& X, const vector<double>& y) {
        double total_error = 0.0;
        int n = X.size();
        
        for (int i = 0; i < n; i++) {
            double prediction = slope * X[i] + intercept;
            double error = prediction - y[i];
            total_error += error * error;
        }
        
        return total_error / (2.0 * n);
    }
    
    void gradient_descent(const vector<double>& X, const vector<double>& y) {
        int n = X.size();
        
        for (int iter = 0; iter < iterations; iter++) {
            double slope_gradient = 0.0;
            double intercept_gradient = 0.0;
            
            for (int i = 0; i < n; i++) {
                double prediction = slope * X[i] + intercept;
                double error = prediction - y[i];
                
                slope_gradient += error * X[i];
                intercept_gradient += error;
            }
            
            slope_gradient /= n;
            intercept_gradient /= n;
            
            slope -= learning_rate * slope_gradient;
            intercept -= learning_rate * intercept_gradient;
            
            cost_history.push_back(calculate_cost(X, y));
        }
    }

public:
    LinearRegression(double lr = 0.01, int iter = 1000) 
        : slope(0.0), intercept(0.0), learning_rate(lr), iterations(iter) {}
    
    void fit(const vector<double>& X, const vector<double>& y) {
        cout << "Training... ";
        gradient_descent(X, y);
        cout << "Done!" << endl;
    }
    
    double predict(double x) {
        return slope * x + intercept;
    }
    
    vector<double> predict(const vector<double>& X) {
        vector<double> predictions;
        for (double x : X) {
            predictions.push_back(predict(x));
        }
        return predictions;
    }
    
    double r_squared(const vector<double>& X, const vector<double>& y) {
        double y_mean = accumulate(y.begin(), y.end(), 0.0) / y.size();
        double ss_total = 0.0, ss_residual = 0.0;
        
        for (size_t i = 0; i < X.size(); i++) {
            double prediction = predict(X[i]);
            ss_residual += pow(y[i] - prediction, 2);
            ss_total += pow(y[i] - y_mean, 2);
        }
        
        return 1.0 - (ss_residual / ss_total);
    }
    
    double mean_squared_error(const vector<double>& X, const vector<double>& y) {
        double mse = 0.0;
        for (size_t i = 0; i < X.size(); i++) {
            double error = y[i] - predict(X[i]);
            mse += error * error;
        }
        return mse / X.size();
    }
    
    double mean_absolute_error(const vector<double>& X, const vector<double>& y) {
        double mae = 0.0;
        for (size_t i = 0; i < X.size(); i++) {
            mae += abs(y[i] - predict(X[i]));
        }
        return mae / X.size();
    }
    
    void display_model() {
        cout << "y = " << fixed << setprecision(4) 
             << slope << "x + " << intercept << endl;
    }
    
    vector<double> get_cost_history() { return cost_history; }
};

void example_student_scores() {
    cout << "\n=== Example 1: Exam Scores vs Study Hours ===" << endl;
    
    vector<double> study_hours = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
    vector<double> exam_scores = {45, 51, 58, 64, 70, 76, 82, 88, 94, 100};
    
    LinearRegression model(0.01, 1000);
    model.fit(study_hours, exam_scores);
    
    cout << "Model: ";
    model.display_model();
    cout << "R² = " << fixed << setprecision(4) 
         << model.r_squared(study_hours, exam_scores) << endl;
    
    cout << "\nPredictions:" << endl;
    vector<double> new_hours = {2.5, 5.5, 8.5};
    for (double hours : new_hours) {
        cout << hours << " hours → " << setprecision(1) 
             << model.predict(hours) << " score" << endl;
    }
}

void example_salary_prediction() {
    cout << "\n=== Example 2: Salary vs Experience ===" << endl;
    
    vector<double> years_exp = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    vector<double> salary = {40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95};
    
    LinearRegression model(0.01, 1000);
    model.fit(years_exp, salary);
    
    cout << "Model: ";
    model.display_model();
    cout << "R² = " << fixed << setprecision(4) 
         << model.r_squared(years_exp, salary) << endl;
    
    cout << "\nPredictions:" << endl;
    vector<double> new_years = {3.5, 7.5, 15};
    for (double years : new_years) {
        cout << years << " years → $" << setprecision(0) 
             << (model.predict(years) * 1000) << endl;
    }
}

void example_learning_rate_comparison() {
    cout << "\n=== Example 3: Learning Rate Impact ===" << endl;
    
    vector<double> X = {1, 2, 3, 4, 5};
    vector<double> y = {2, 4, 6, 8, 10};
    
    vector<double> learning_rates = {0.001, 0.01, 0.1};
    
    for (double lr : learning_rates) {
        LinearRegression model(lr, 500);
        model.fit(X, y);
        
        vector<double> cost_history = model.get_cost_history();
        cout << "LR=" << lr << " → Final cost: " 
             << fixed << setprecision(6) << cost_history.back() << endl;
    }
}

int main() {
    try {
        example_student_scores();
        example_salary_prediction();
        example_learning_rate_comparison();
        
        cout << "\n✓ All examples completed!\n" << endl;
        
    } catch (const exception& e) {
        cerr << "Error: " << e.what() << endl;
        return 1;
    }
    
    return 0;
}
