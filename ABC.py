import numpy as np
import random
import matplotlib.pyplot as plt

class ArtificialBeeColony:
    def __init__(self, objective_function, limits, NP=40, MCN=100, limit_trial=20):
        """
        Khởi tạo thuật toán ABC dựa trên [cite: 142, 143, 145, 146]
        
        Tham số:
            objective_function: Hàm mục tiêu f(x) cần tối ưu (Minimize).
            limits: Giới hạn không gian tìm kiếm [(min_1, max_1), ..., (min_D, max_D)].
            NP (Population Size): Tổng số ong. Số nguồn thức ăn (SN) = NP/2.
            MCN: Số vòng lặp tối đa.
            limit_trial: Giới hạn số lần thử (Limit) trước khi kích hoạt Ong trinh sát.
        """
        self.func = objective_function
        self.limits = np.array(limits)
        self.NP = NP
        self.SN = int(NP / 2)  # Số lượng nguồn thức ăn = Số ong thợ 
        self.MCN = MCN
        self.limit = limit_trial
        self.D = len(limits)   # Số chiều của bài toán [cite: 147]

        # Khởi tạo các mảng dữ liệu
        self.foods = np.zeros((self.SN, self.D))     # Vị trí các nguồn thức ăn (nghiệm)
        self.f = np.zeros(self.SN)                   # Giá trị hàm mục tiêu f(x)
        self.fitness = np.zeros(self.SN)             # Độ thích nghi (fitness)
        self.trial_counters = np.zeros(self.SN)      # Biến đếm số lần thử cho giới hạn Limit
        self.best_solution = None
        self.best_f = float('inf')
        self.history = []  # Lưu lịch sử hội tụ

    def calculate_fitness(self, f_value):
        """
        Chuyển đổi giá trị hàm mục tiêu sang độ thích nghi (Fitness)
        Công thức: fit = 1/(1+f) nếu f>=0, ngược lại 1+|f|
        """
        if f_value >= 0:
            return 1.0 / (1.0 + f_value)
        else:
            return 1.0 + abs(f_value)

    def initialize_population(self):
        """
        Bước 1: Khởi tạo quần thể ngẫu nhiên  (Dòng 1 Algorithm 1)
        """
        for i in range(self.SN):
            for j in range(self.D):
                x_min, x_max = self.limits[j]
                # Công thức khởi tạo tương tự Ong trinh sát 
                self.foods[i][j] = x_min + random.random() * (x_max - x_min)
            
            self.f[i] = self.func(self.foods[i])
            self.fitness[i] = self.calculate_fitness(self.f[i])
            
            # Cập nhật Global Best
            if self.f[i] < self.best_f:
                self.best_f = self.f[i]
                self.best_solution = self.foods[i].copy()

    def employed_bees_phase(self):
        """
        Giai đoạn Ong thợ (Employed Bees Phase) [cite: 151, 181]
        """
        for i in range(self.SN):
            # Tạo nghiệm mới v_i
            new_solution = self.foods[i].copy()
            
            # Chọn ngẫu nhiên k khác i [cite: 160]
            k = i
            while k == i:
                k = random.randint(0, self.SN - 1)
            
            # Chọn ngẫu nhiên chiều j [cite: 161]
            j = random.randint(0, self.D - 1)
            
            # Phi là số ngẫu nhiên [-1, 1] [cite: 163]
            phi = random.uniform(-1, 1)
            
            # Công thức (2): v_{ij} = x_{ij} + phi * (x_{ij} - x_{kj}) [cite: 155]
            new_solution[j] = self.foods[i][j] + phi * (self.foods[i][j] - self.foods[k][j])
            
            # Ràng buộc biên (Optional nhưng khuyến nghị)
            new_solution[j] = np.clip(new_solution[j], self.limits[j][0], self.limits[j][1])

            # Đánh giá nghiệm mới
            new_f = self.func(new_solution)
            new_fitness = self.calculate_fitness(new_f)

            # Lựa chọn tham lam (Greedy Selection) [cite: 165]
            if new_fitness > self.fitness[i]:
                self.foods[i] = new_solution
                self.f[i] = new_f
                self.fitness[i] = new_fitness
                self.trial_counters[i] = 0 # Reset trial
            else:
                self.trial_counters[i] += 1 # Tăng biến đếm thất bại

    def onlooker_bees_phase(self):
        """
        Giai đoạn Ong quan sát (Onlooker Bees Phase) [cite: 166, 181]
        """
        # Tính xác suất chọn lọc P_i theo công thức (3) 
        sum_fitness = np.sum(self.fitness)
        prob = self.fitness / sum_fitness

        t = 0 # Số ong quan sát đã chọn xong nguồn thức ăn
        i = 0 # Index nguồn thức ăn hiện tại
        
        while t < self.SN:
            # Vòng quay Roulette Wheel dựa trên xác suất P_i
            r = random.random()
            
            if r < prob[i]: # Nếu được chọn
                t += 1 # Một con ong quan sát đã nhận nhiệm vụ
                
                # Logic cập nhật vị trí giống hệt Ong thợ  (Dòng 13)
                new_solution = self.foods[i].copy()
                k = i
                while k == i:
                    k = random.randint(0, self.SN - 1)
                j = random.randint(0, self.D - 1)
                phi = random.uniform(-1, 1)
                
                # Công thức (2)
                new_solution[j] = self.foods[i][j] + phi * (self.foods[i][j] - self.foods[k][j])
                new_solution[j] = np.clip(new_solution[j], self.limits[j][0], self.limits[j][1])
                
                new_f = self.func(new_solution)
                new_fitness = self.calculate_fitness(new_f)
                
                # Lựa chọn tham lam
                if new_fitness > self.fitness[i]:
                    self.foods[i] = new_solution
                    self.f[i] = new_f
                    self.fitness[i] = new_fitness
                    self.trial_counters[i] = 0
                else:
                    self.trial_counters[i] += 1
            
            # Chuyển sang nguồn thức ăn tiếp theo (vòng tròn)
            i = (i + 1) % self.SN

    def scout_bees_phase(self):
        """
        Giai đoạn Ong trinh sát (Scout Bees Phase) [cite: 173, 181]
        """
        for i in range(self.SN):
            # Nếu số lần thử vượt quá Limit 
            if self.trial_counters[i] > self.limit:
                # Tạo nguồn mới ngẫu nhiên theo công thức (4) 
                for j in range(self.D):
                    x_min, x_max = self.limits[j]
                    self.foods[i][j] = x_min + random.random() * (x_max - x_min)
                
                # Đánh giá lại và reset trial
                self.f[i] = self.func(self.foods[i])
                self.fitness[i] = self.calculate_fitness(self.f[i])
                self.trial_counters[i] = 0
                # print(f"-> Scout Bee đã khởi tạo lại nguồn thức ăn thứ {i}")

    def update_global_best(self):
        """
        Cập nhật nghiệm tốt nhất toàn cục sau mỗi vòng lặp  (Dòng 20)
        """
        min_f_index = np.argmin(self.f)
        if self.f[min_f_index] < self.best_f:
            self.best_f = self.f[min_f_index]
            self.best_solution = self.foods[min_f_index].copy()

    def run(self):
        """
        Hàm chính điều khiển luồng thuật toán (Cycle loop) 
        """
        self.initialize_population()
        self.history = []  # Reset lịch sử
        
        for cycle in range(self.MCN):
            self.employed_bees_phase()  # Giai đoạn 1
            self.onlooker_bees_phase()  # Giai đoạn 2
            self.scout_bees_phase()     # Giai đoạn 3
            self.update_global_best()   # Lưu nghiệm tốt nhất
            
            # Lưu lịch sử hội tụ
            self.history.append(self.best_f)
            
            # In kết quả theo dõi mỗi 10 vòng lặp
            if (cycle + 1) % 10 == 0:
                print(f"Cycle {cycle+1}: Best Cost = {self.best_f:.6f}")
            
        return self.best_solution, self.best_f
    
    def plot_convergence(self):
        """
        Vẽ biểu đồ hội tụ của thuật toán
        """
        plt.figure(figsize=(10, 6))
        plt.plot(range(1, len(self.history) + 1), self.history, 'b-', linewidth=2)
        plt.xlabel('Số vòng lặp (Cycle)', fontsize=12)
        plt.ylabel('Giá trị hàm mục tiêu (Best Cost)', fontsize=12)
        plt.title('Biểu đồ hội tụ thuật toán ABC', fontsize=14)
        plt.grid(True, linestyle='--', alpha=0.7)
        plt.yscale('log')  # Thang logarit để thấy rõ sự hội tụ
        plt.tight_layout()
        plt.show()

# --- VÍ DỤ SỬ DỤNG ---

# 1. Định nghĩa hàm mục tiêu (Ví dụ: Hàm Sphere - Tổng bình phương)
# f(x) = x1^2 + x2^2 + ... + xn^2. Min = 0 tại (0,0,...,0)
def sphere_function(x):
    return np.sum(x**2)

# 2. Thiết lập tham số
# Bài toán 5 chiều (D=5), miền giá trị [-100, 100]
dims = 5
bounds = [(-100, 100)] * dims 

# 3. Chạy thuật toán
# NP=50 (25 employed, 25 onlooker), Chạy 100 vòng, Limit=20
abc_solver = ArtificialBeeColony(
    objective_function=sphere_function,
    limits=bounds,
    NP=50,
    MCN=100,
    limit_trial=20
)

print("--- BẮT ĐẦU CHẠY THUẬT TOÁN ABC ---")
best_sol, best_val = abc_solver.run()

print("\n--- KẾT QUẢ ---")
print(f"Nghiệm tốt nhất tìm thấy: {best_sol}")
print(f"Giá trị mục tiêu tối ưu: {best_val}")

# Vẽ biểu đồ hội tụ
abc_solver.plot_convergence()