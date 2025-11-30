import numpy as np
import random
import copy

class HybridABC_GD:
    def __init__(self, obj_func, grad_func, bounds, 
                 pop_size=30, switch_point=50, max_gd_iter=100, 
                 limit=20, learning_rate=0.01):
        
        self.func = obj_func
        self.grad = grad_func
        self.bounds = np.array(bounds)
        self.dim = len(bounds)
        self.pop_size = pop_size
        self.switch_point = switch_point
        self.max_gd_iter = max_gd_iter
        self.limit = limit
        self.lr = learning_rate
        
        # Khởi tạo quần thể ngẫu nhiên
        self.population = np.zeros((self.pop_size, self.dim))
        for i in range(self.dim):
            self.population[:, i] = np.random.uniform(self.bounds[i][0], self.bounds[i][1], self.pop_size)
            
        self.fitness = np.zeros(self.pop_size)
        self.costs = np.zeros(self.pop_size)
        self.trials = np.zeros(self.pop_size)
        
        # Tính giá trị ban đầu
        for i in range(self.pop_size):
            self.costs[i] = self.func(self.population[i])
            self.fitness[i] = self._cal_fitness_val(self.costs[i])
            
        # Lưu nghiệm tốt nhất toàn cục
        best_idx = np.argmin(self.costs)
        self.best_sol = copy.deepcopy(self.population[best_idx])
        self.best_cost = self.costs[best_idx]

    def _cal_fitness_val(self, cost):
        if cost >= 0: return 1 / (1 + cost)
        else: return 1 + abs(cost)

    def _abc_search(self, idx):
        """Phương trình tìm kiếm chuẩn của ABC (Giai đoạn 1)"""
        # Chọn k khác idx
        k = idx
        while k == idx: k = random.randint(0, self.pop_size - 1)
        
        phi = random.uniform(-1, 1)
        j = random.randint(0, self.dim - 1)
        
        new_sol = copy.deepcopy(self.population[idx])
        new_sol[j] = self.population[idx][j] + phi * (self.population[idx][j] - self.population[k][j])
        
        # Kẹp biên
        new_sol[j] = np.clip(new_sol[j], self.bounds[j][0], self.bounds[j][1])
        return new_sol

    def run(self):
        print(f"-TÌM KIẾM THÔ (ABC)")
        # while iter < Switch Point
        for it in range(self.switch_point):
            
            # 1. Ong thợ
            for i in range(self.pop_size):
                new_sol = self._abc_search(i)
                new_cost = self.func(new_sol)
                new_fit = self._cal_fitness_val(new_cost)
                
                if new_fit > self.fitness[i]:
                    self.population[i] = new_sol
                    self.fitness[i] = new_fit
                    self.costs[i] = new_cost
                    self.trials[i] = 0
                else:
                    self.trials[i] += 1

            # 2. Ong quan sát
            prob = self.fitness / np.sum(self.fitness)
            i, t = 0, 0
            while t < self.pop_size:
                if random.random() < prob[i]:
                    t += 1
                    new_sol = self._abc_search(i)
                    new_cost = self.func(new_sol)
                    new_fit = self._cal_fitness_val(new_cost)
                    if new_fit > self.fitness[i]:
                        self.population[i] = new_sol
                        self.fitness[i] = new_fit
                        self.costs[i] = new_cost
                        self.trials[i] = 0
                    else:
                        self.trials[i] += 1
                i = (i + 1) % self.pop_size

            # 3. Ong trinh sát
            max_trial_idx = np.argmax(self.trials)
            if self.trials[max_trial_idx] > self.limit:
                self.population[max_trial_idx] = np.random.uniform(
                    self.bounds[:, 0], self.bounds[:, 1], self.dim
                )
                self.costs[max_trial_idx] = self.func(self.population[max_trial_idx])
                self.fitness[max_trial_idx] = self._cal_fitness_val(self.costs[max_trial_idx])
                self.trials[max_trial_idx] = 0

            # Cập nhật Best
            curr_best_idx = np.argmin(self.costs)
            if self.costs[curr_best_idx] < self.best_cost:
                self.best_cost = self.costs[curr_best_idx]
                self.best_sol = copy.deepcopy(self.population[curr_best_idx])
            
            if (it+1) % 10 == 0:
                print(f"Iter {it+1}/{self.switch_point} (ABC) - Best Cost: {self.best_cost}")

        print(f"Kết quả ABC -> {self.best_cost}")
        
        # Giai đoạn 2: x_start <- x_best
        current_gd_sol = copy.deepcopy(self.best_sol)
        current_gd_cost = self.best_cost
        
        print(f"-TINH CHỈNH TINH (GRADIENT DESCENT)")
        # While chưa hội tụ (hoặc max iter)
        for it in range(self.max_gd_iter):
            
            # Tính Gradient
            grad = self.grad(current_gd_sol)
            
            # Cập nhật
            current_gd_sol = current_gd_sol - self.lr * grad
            
            # Kẹp biên
            current_gd_sol = np.clip(current_gd_sol, self.bounds[:, 0], self.bounds[:, 1])
            
            # Tính lại cost
            new_cost = self.func(current_gd_sol)
            
            # Kiểm tra độ cải thiện
            if abs(current_gd_cost - new_cost) < 1e-6:
                print(f"Gradient Descent hội tụ tại vòng lặp {it+1}")
                current_gd_cost = new_cost
                break
                
            current_gd_cost = new_cost
            
        self.best_sol = current_gd_sol
        self.best_cost = current_gd_cost
        
        return self.best_sol, self.best_cost


# Hàm Rastrigin
def rastrigin(x):
    A = 10
    return A * len(x) + sum([(xi**2 - A * np.cos(2 * np.pi * xi)) for xi in x])

# Đạo hàm của hàm Rastrigin 
def rastrigin_grad(x):
    A = 10
    return 2 * x + 2 * np.pi * A * np.sin(2 * np.pi * x)

if __name__ == "__main__":
    # Cấu hình không gian tìm kiếm
    DIM = 5
    BOUNDS = [(-5.12, 5.12)] * DIM
    
    # Khởi tạo thuật toán
    hybrid_solver = HybridABC_GD(
        obj_func=rastrigin,
        grad_func=rastrigin_grad,
        bounds=BOUNDS,
        pop_size=30,
        switch_point=50,   # Chạy ABC 50 vòng
        max_gd_iter=100,   # Sau đó chạy GD 100 vòng
        learning_rate=0.001
    )
    
    print("Bắt đầu chạy Hybrid ABC - Gradient Descent")
    best_x, best_f = hybrid_solver.run()
    
    print("-KẾT QUẢ CUỐI CÙNG")
    print(f"Vị trí tối ưu: {best_x}")
    print(f"Giá trị hàm mục tiêu (Min): {best_f}")