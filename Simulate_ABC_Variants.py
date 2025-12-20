import numpy as np
import random
import matplotlib.pyplot as plt

# ==========================================
# 1. CLASS CƠ SỞ: STANDARD ABC
# ==========================================
class StandardABC:
    def __init__(self, objective_function, limits, NP=40, MCN=100, limit_trial=20):
        self.func = objective_function
        self.limits = np.array(limits)
        self.NP = NP
        self.SN = int(NP / 2)
        self.MCN = MCN
        self.limit = limit_trial
        self.D = len(limits)
        
        # Dữ liệu
        self.foods = np.zeros((self.SN, self.D))
        self.f = np.zeros(self.SN)
        self.fitness = np.zeros(self.SN)
        self.trial_counters = np.zeros(self.SN)
        self.best_solution = None
        self.best_f = float('inf')
        self.history = []

    def calculate_fitness(self, f_value):
        if f_value >= 0:
            return 1.0 / (1.0 + f_value)
        else:
            return 1.0 + abs(f_value)

    def initialize_population(self):
        for i in range(self.SN):
            for j in range(self.D):
                x_min, x_max = self.limits[j]
                self.foods[i][j] = x_min + random.random() * (x_max - x_min)
            self.f[i] = self.func(self.foods[i])
            self.fitness[i] = self.calculate_fitness(self.f[i])
            
            if self.f[i] < self.best_f:
                self.best_f = self.f[i]
                self.best_solution = self.foods[i].copy()

    # --- Phương thức sinh nghiệm mới (Core method để Override) ---
    def generate_candidate(self, i):
        new_solution = self.foods[i].copy()
        
        # Chọn k khác i
        k = i
        while k == i:
            k = random.randint(0, self.SN - 1)
        
        # Chọn chiều j
        j = random.randint(0, self.D - 1)
        
        # Tính toán giá trị mới (Standard ABC Equation)
        phi = random.uniform(-1, 1)
        # v_{ij} = x_{ij} + phi * (x_{ij} - x_{kj})
        new_solution[j] = self.foods[i][j] + phi * (self.foods[i][j] - self.foods[k][j])
        
        # Ràng buộc biên
        new_solution[j] = np.clip(new_solution[j], self.limits[j][0], self.limits[j][1])
        
        return new_solution

    def employed_bees_phase(self):
        for i in range(self.SN):
            new_solution = self.generate_candidate(i)
            new_f = self.func(new_solution)
            new_fitness = self.calculate_fitness(new_f)

            if new_fitness > self.fitness[i]:
                self.foods[i] = new_solution
                self.f[i] = new_f
                self.fitness[i] = new_fitness
                self.trial_counters[i] = 0
            else:
                self.trial_counters[i] += 1

    def onlooker_bees_phase(self):
        sum_fitness = np.sum(self.fitness)
        # Tránh chia cho 0
        if sum_fitness == 0: sum_fitness = 1e-9
        prob = self.fitness / sum_fitness

        t = 0
        i = 0
        while t < self.SN:
            if random.random() < prob[i]:
                t += 1
                new_solution = self.generate_candidate(i)
                new_f = self.func(new_solution)
                new_fitness = self.calculate_fitness(new_f)

                if new_fitness > self.fitness[i]:
                    self.foods[i] = new_solution
                    self.f[i] = new_f
                    self.fitness[i] = new_fitness
                    self.trial_counters[i] = 0
                else:
                    self.trial_counters[i] += 1
            i = (i + 1) % self.SN

    def scout_bees_phase(self):
        for i in range(self.SN):
            if self.trial_counters[i] > self.limit:
                for j in range(self.D):
                    x_min, x_max = self.limits[j]
                    self.foods[i][j] = x_min + random.random() * (x_max - x_min)
                self.f[i] = self.func(self.foods[i])
                self.fitness[i] = self.calculate_fitness(self.f[i])
                self.trial_counters[i] = 0

    def update_global_best(self):
        min_f_index = np.argmin(self.f)
        if self.f[min_f_index] < self.best_f:
            self.best_f = self.f[min_f_index]
            self.best_solution = self.foods[min_f_index].copy()

    def run(self):
        self.initialize_population()
        self.history = []
        
        for cycle in range(self.MCN):
            self.employed_bees_phase()
            self.onlooker_bees_phase()
            self.scout_bees_phase()
            self.update_global_best()
            self.history.append(self.best_f)
            
        return self.best_solution, self.best_f

# ==========================================
# 2. BIẾN THỂ 1: GBEST-GUIDED ABC (GABC)
# ==========================================
class GbestABC(StandardABC):
    def generate_candidate(self, i):
        """
        Override hàm sinh nghiệm theo công thức GABC
        v_{ij} = x_{ij} + phi*(x_{ij} - x_{kj}) + psi*(x_{best,j} - x_{ij})
        """
        new_solution = self.foods[i].copy()
        
        k = i
        while k == i:
            k = random.randint(0, self.SN - 1)
        j = random.randint(0, self.D - 1)
        
        phi = random.uniform(-1, 1)
        psi = random.uniform(0, 1.5) # Hệ số dẫn hướng Gbest [0, 1.5]
        
        # Công thức GABC
        term1 = phi * (self.foods[i][j] - self.foods[k][j])
        term2 = psi * (self.best_solution[j] - self.foods[i][j])
        
        new_solution[j] = self.foods[i][j] + term1 + term2
        new_solution[j] = np.clip(new_solution[j], self.limits[j][0], self.limits[j][1])
        
        return new_solution

# ==========================================
# 3. BIẾN THỂ 2: HYBRID ABC - GRADIENT DESCENT
# ==========================================
class HybridABC_GD(StandardABC):
    def __init__(self, objective_function, gradient_function, limits, NP=40, MCN=100, limit_trial=20, switch_ratio=0.6, learning_rate=0.01):
        super().__init__(objective_function, limits, NP, MCN, limit_trial)
        self.grad_func = gradient_function
        self.switch_point = int(MCN * switch_ratio) # Điểm chuyển giao (VD: 60% số vòng lặp)
        self.lr = learning_rate

    def run(self):
        self.initialize_population()
        self.history = []
        
        # Giai đoạn 1: Chạy ABC (Coarse Search)
        # Chạy cho đến điểm chuyển giao (Switch Point)
        for cycle in range(self.switch_point):
            self.employed_bees_phase()
            self.onlooker_bees_phase()
            self.scout_bees_phase()
            self.update_global_best()
            self.history.append(self.best_f)
        
        # Giai đoạn 2: Chạy Gradient Descent (Fine Tuning)
        # Bắt đầu từ nghiệm tốt nhất của giai đoạn ABC
        current_sol = self.best_solution.copy()
        current_val = self.best_f
        
        for cycle in range(self.switch_point, self.MCN):
            # Tính Gradient
            grad = self.grad_func(current_sol)
            
            # Cập nhật: x = x - learning_rate * gradient
            current_sol = current_sol - self.lr * grad
            
            # Ràng buộc biên
            current_sol = np.clip(current_sol, self.limits[:, 0], self.limits[:, 1])
            
            # Đánh giá lại
            current_val = self.func(current_sol)
            
            # Lưu lịch sử
            if current_val < self.best_f:
                self.best_f = current_val
                self.best_solution = current_sol.copy()
            
            self.history.append(self.best_f)
            
        return self.best_solution, self.best_f

# ==========================================
# 4. CHƯƠNG TRÌNH CHÍNH & VẼ BIỂU ĐỒ
# ==========================================

# Định nghĩa hàm mục tiêu: Sphere Function (Hàm cầu)
# f(x) = sum(x_i^2). Min = 0 tại x = [0, 0, ...]
def sphere_function(x):
    return np.sum(x**2)

# Đạo hàm của Sphere Function (Dùng cho GD)
# f'(x) = 2*x
def sphere_gradient(x):
    return 2 * x

def run_comparison():
    # Tham số chung
    D = 30                # Số chiều (để thấy rõ độ khó)
    bounds = [(-100, 100)] * D
    NP = 40               # Số ong
    MCN = 200             # Tổng số vòng lặp
    LIMIT = 20
    
    print(f"Đang chạy mô phỏng so sánh trên hàm Sphere ({D} chiều)...")
    
    # 1. Chạy Standard ABC
    print("-> Running Standard ABC...")
    abc = StandardABC(sphere_function, bounds, NP, MCN, LIMIT)
    _, _ = abc.run()
    
    # 2. Chạy Gbest-guided ABC
    print("-> Running Gbest-guided ABC...")
    gabc = GbestABC(sphere_function, bounds, NP, MCN, LIMIT)
    _, _ = gabc.run()
    
    # 3. Chạy Hybrid ABC-GD
    # Switch point tại 50% (vòng 100), learning rate 0.1
    print("-> Running Hybrid ABC-GD...")
    hybrid = HybridABC_GD(sphere_function, sphere_gradient, bounds, NP, MCN, LIMIT, switch_ratio=0.5, learning_rate=0.1)
    _, _ = hybrid.run()
    
    # 4. Vẽ biểu đồ so sánh
    plt.figure(figsize=(10, 6))
    
    iterations = range(1, MCN + 1)
    
    # Plot Standard ABC (Blue)
    plt.plot(iterations, abc.history, 'b-', linewidth=1.5, label='Standard ABC')
    
    # Plot GABC (Red dashed)
    plt.plot(iterations, gabc.history, 'r--', linewidth=1.5, label='Gbest-guided ABC')
    
    # Plot Hybrid (Green thick)
    plt.plot(iterations, hybrid.history, 'g-', linewidth=2.5, label='Hybrid ABC-GD')
    
    # Đánh dấu điểm chuyển giao của Hybrid
    switch_idx = hybrid.switch_point - 1
    if 0 <= switch_idx < len(hybrid.history):
        plt.scatter(hybrid.switch_point, hybrid.history[switch_idx], color='black', zorder=5)
        plt.text(hybrid.switch_point, hybrid.history[switch_idx], ' Switch Point (GD Start)', fontsize=9, verticalalignment='bottom')

    plt.yscale('log') # Quan trọng: Dùng thang log để thấy rõ sự khác biệt khi về gần 0
    plt.xlabel('Số vòng lặp (Iterations)')
    plt.ylabel('Giá trị tối ưu (Cost Value) - Log Scale')
    plt.title(f'So sánh hội tụ: ABC vs GABC vs Hybrid ABC-GD\nHàm Sphere, D={D}')
    plt.grid(True, which="both", ls="-", alpha=0.4)
    plt.legend()
    plt.tight_layout()
    
    print("\nĐã hoàn tất! Đang hiển thị biểu đồ...")
    plt.show()

if __name__ == "__main__":
    run_comparison()