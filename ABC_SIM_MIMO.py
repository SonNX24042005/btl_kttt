import numpy as np
import math
import random
import matplotlib.pyplot as plt

# =============================================================================
# PHẦN 1: MÔ PHỎNG MÔI TRƯỜNG SIM-MIMO (Dựa trên Mục 5 & 6 báo cáo)
# =============================================================================
class SimMimoEnvironment:
    """
    Lớp này mô phỏng bài toán tối ưu hóa hệ thống SIM-MIMO.
    Mục tiêu: Tìm cấu hình pha (Phase Configuration) để tối thiểu hóa NMSE.
    """
    def __init__(self, num_elements, num_transmit, num_receive):
        self.D = num_elements       # Số lượng phần tử metasurface (Biến quyết định)
        self.Nt = num_transmit      # Số ăng-ten phát
        self.Nr = num_receive       # Số ăng-ten thu
        
        # Khởi tạo ma trận kênh truyền giả định (Do không có dữ liệu thực tế)
        # G: Kênh vật lý giữa máy phát và máy thu (Complex Gaussian)
        np.random.seed(42)
        self.G = (np.random.randn(self.Nr, self.D) + 1j * np.random.randn(self.Nr, self.D)) / np.sqrt(2)
        
        # H_target: Kênh truyền mong muốn (Lý tưởng)
        self.H_target = (np.random.randn(self.Nr, self.Nt) + 1j * np.random.randn(self.Nr, self.Nt)) / np.sqrt(2)
        
        # H_tx: Kênh từ máy phát đến metasurface (Giả định đơn giản hóa)
        self.H_tx = (np.random.randn(self.D, self.Nt) + 1j * np.random.randn(self.D, self.Nt)) / np.sqrt(2)

    def calculate_nmse(self, phases):
        """
        Tính toán hàm mục tiêu NMSE (Normalized Mean Square Error).
        Công thức (11) trong báo cáo.
        Input: phases (vector 1 chiều chứa các góc pha theta [0, 2pi])
        """
        # 1. Chuyển đổi từ góc pha sang số phức (Ràng buộc Unit Modulus: |e^j*theta| = 1)
        # Báo cáo Mục 5.1.2: phase_transmit = exp(j * phase)
        phi_diagonal = np.diag(np.exp(1j * phases))
        
        # 2. Tính kênh tổng hợp H_SIM
        # Công thức đơn giản hóa: H_SIM = G * Phi * H_tx
        # (Trong báo cáo thực tế là tích chuỗi các ma trận truyền dẫn, ở đây mô phỏng tích chập)
        H_sim = self.G @ phi_diagonal @ self.H_tx
        
        # 3. Tính NMSE
        # Error = || H_sim - H_target ||_F^2 / || H_target ||_F^2
        diff = H_sim - self.H_target
        numerator = np.linalg.norm(diff, 'fro') ** 2
        denominator = np.linalg.norm(self.H_target, 'fro') ** 2
        
        nmse = numerator / denominator
        return nmse

# =============================================================================
# PHẦN 2: THUẬT TOÁN BẦY ONG NHÂN TẠO (ABC) GỐC (Dựa trên Mục 2 & 3)
# =============================================================================
class ABC_Algorithm:
    def __init__(self, env, NP=50, max_iter=100, limit=20):
        """
        NP: Kích thước quần thể (Number of Population)
        max_iter: Số vòng lặp tối đa (MCN)
        limit: Giới hạn số lần thử không cải thiện để kích hoạt Ong trinh sát
        """
        self.env = env
        self.NP = NP 
        self.D = env.D # Số chiều bài toán (Số phần tử pha)
        self.max_iter = max_iter
        self.limit = limit
        
        # Số lượng nguồn thức ăn = NP / 2 (Theo mục 2.2.1)
        self.FoodNumber = int(self.NP / 2) 
        
        # Khởi tạo các biến
        self.foods = np.zeros((self.FoodNumber, self.D)) # Vị trí nguồn thức ăn (Các vector pha)
        self.f = np.zeros(self.FoodNumber)               # Giá trị hàm mục tiêu (NMSE)
        self.fitness = np.zeros(self.FoodNumber)         # Độ thích nghi (Fitness)
        self.trial = np.zeros(self.FoodNumber)           # Bộ đếm số lần không cải thiện
        self.prob = np.zeros(self.FoodNumber)            # Xác suất chọn (cho Ong quan sát)
        
        self.global_best_params = np.zeros(self.D)
        self.global_best_cost = float('inf')             # NMSE nhỏ nhất toàn cục
        self.best_cost_history = []                      # Lưu lịch sử để vẽ biểu đồ

    def calculate_fitness(self, objective_value):
        """
        Chuyển đổi hàm mục tiêu sang độ thích nghi.
        Công thức (5) trong báo cáo: fit = 1 / (1 + f) nếu f >= 0
        """
        if objective_value >= 0:
            return 1 / (1 + objective_value)
        else:
            return 1 + abs(objective_value)

    def initialize(self):
        """
        Bước 1: Khởi tạo quần thể (Mục 6.3.1)
        """
        print("Đang khởi tạo quần thể ban đầu...")
        for i in range(self.FoodNumber):
            # Khởi tạo ngẫu nhiên trong khoảng [0, 2pi]
            self.foods[i] = np.random.uniform(0, 2 * np.pi, self.D)
            # Tính giá trị hàm mục tiêu
            self.f[i] = self.env.calculate_nmse(self.foods[i])
            # Tính fitness
            self.fitness[i] = self.calculate_fitness(self.f[i])
            # Reset trial
            self.trial[i] = 0
            
        # Lưu nghiệm tốt nhất ban đầu
        best_index = np.argmin(self.f)
        self.global_best_cost = self.f[best_index]
        self.global_best_params = self.foods[best_index].copy()

    def employed_bees_phase(self):
        """
        Bước 2: Giai đoạn Ong thợ (Mục 6.3.2)
        """
        for i in range(self.FoodNumber):
            # Chọn ngẫu nhiên một nguồn khác k khác i
            list_k = list(range(self.FoodNumber))
            list_k.remove(i)
            k = random.choice(list_k)
            
            # Chọn ngẫu nhiên một chiều j
            j = random.randint(0, self.D - 1)
            
            # Tạo số ngẫu nhiên phi trong [-1, 1]
            phi = random.uniform(-1, 1)
            
            # Tạo nghiệm mới v_ij = x_ij + phi * (x_ij - x_kj) (Công thức 2)
            new_solution = self.foods[i].copy()
            new_solution[j] = self.foods[i][j] + phi * (self.foods[i][j] - self.foods[k][j])
            
            # XỬ LÝ RÀNG BUỘC BIÊN (Boundary Handling - Mục 5.3.3)
            # Sử dụng Modulo để đảm bảo pha luôn nằm trong [0, 2pi] và liên tục
            new_solution[j] = new_solution[j] % (2 * np.pi)
            
            # Đánh giá nghiệm mới
            new_cost = self.env.calculate_nmse(new_solution)
            new_fitness = self.calculate_fitness(new_cost)
            
            # Lựa chọn tham lam (Greedy Selection)
            if new_fitness > self.fitness[i]:
                self.foods[i] = new_solution
                self.fitness[i] = new_fitness
                self.f[i] = new_cost
                self.trial[i] = 0 # Reset bộ đếm nếu cải thiện
            else:
                self.trial[i] += 1 # Tăng bộ đếm nếu không cải thiện

    def calculate_probabilities(self):
        """
        Tính xác suất chọn lọc cho Ong quan sát.
        Công thức (3): P_i = fit_i / sum(fit)
        """
        sum_fitness = np.sum(self.fitness)
        self.prob = self.fitness / sum_fitness

    def onlooker_bees_phase(self):
        """
        Bước 3: Giai đoạn Ong quan sát (Mục 6.3.3)
        Sử dụng vòng quay Roulette để chọn nguồn thức ăn.
        """
        i = 0
        t = 0 # Biến đếm số ong quan sát đã được gán việc
        while t < self.FoodNumber:
            # Quay vòng quay (chọn ngẫu nhiên r)
            r = random.uniform(0, 1)
            
            if r < self.prob[i]: # Nếu được chọn
                t += 1
                
                # Logic tìm kiếm tương tự Ong thợ
                list_k = list(range(self.FoodNumber))
                list_k.remove(i)
                k = random.choice(list_k)
                j = random.randint(0, self.D - 1)
                phi = random.uniform(-1, 1)
                
                new_solution = self.foods[i].copy()
                new_solution[j] = self.foods[i][j] + phi * (self.foods[i][j] - self.foods[k][j])
                
                # Xử lý biên (Modulo)
                new_solution[j] = new_solution[j] % (2 * np.pi)
                
                new_cost = self.env.calculate_nmse(new_solution)
                new_fitness = self.calculate_fitness(new_cost)
                
                if new_fitness > self.fitness[i]:
                    self.foods[i] = new_solution
                    self.fitness[i] = new_fitness
                    self.f[i] = new_cost
                    self.trial[i] = 0
                else:
                    self.trial[i] += 1
            
            # Chuyển sang nguồn tiếp theo, quay vòng nếu hết danh sách
            i += 1
            if i == self.FoodNumber:
                i = 0

    def scout_bees_phase(self):
        """
        Bước 4: Giai đoạn Ong trinh sát (Mục 6.3.4)
        Nếu trial > limit -> Tạo mới ngẫu nhiên
        """
        for i in range(self.FoodNumber):
            if self.trial[i] > self.limit:
                # print(f"-> Ong trinh sát kích hoạt tại nguồn {i} (Trial: {self.trial[i]})")
                # Tạo ngẫu nhiên mới (Công thức 4)
                self.foods[i] = np.random.uniform(0, 2 * np.pi, self.D)
                self.f[i] = self.env.calculate_nmse(self.foods[i])
                self.fitness[i] = self.calculate_fitness(self.f[i])
                self.trial[i] = 0

    def memorize_best_source(self):
        """
        Cập nhật nghiệm tốt nhất toàn cục
        """
        current_best_index = np.argmin(self.f)
        current_best_cost = self.f[current_best_index]
        
        if current_best_cost < self.global_best_cost:
            self.global_best_cost = current_best_cost
            self.global_best_params = self.foods[current_best_index].copy()

    def run(self):
        """
        Vòng lặp chính của thuật toán
        """
        self.initialize()
        self.memorize_best_source()
        self.best_cost_history.append(self.global_best_cost)
        
        print(f"Bắt đầu tối ưu hóa (Max Iter: {self.max_iter})...")
        
        for cycle in range(1, self.max_iter + 1):
            # 1. Ong thợ
            self.employed_bees_phase()
            
            # 2. Tính xác suất
            self.calculate_probabilities()
            
            # 3. Ong quan sát
            self.onlooker_bees_phase()
            
            # 4. Lưu kết quả tốt nhất hiện tại
            self.memorize_best_source()
            
            # 5. Ong trinh sát
            self.scout_bees_phase()
            
            # Lưu lịch sử
            self.best_cost_history.append(self.global_best_cost)
            
            if cycle % 10 == 0 or cycle == 1:
                print(f"Cycle {cycle}: Best NMSE = {self.global_best_cost:.6f}")
                
        print("Kết thúc tối ưu hóa.")
        return self.global_best_params, self.global_best_cost, self.best_cost_history

# =============================================================================
# PHẦN 3: CHƯƠNG TRÌNH CHÍNH (MAIN)
# =============================================================================
if __name__ == "__main__":
    # 1. Cấu hình bài toán
    D = 50           # Số phần tử metasurface (giảm nhỏ để demo nhanh, thực tế ~2000)
    Nt = 4           # Số ăng-ten phát
    Nr = 2           # Số ăng-ten thu
    
    # 2. Khởi tạo môi trường
    env = SimMimoEnvironment(num_elements=D, num_transmit=Nt, num_receive=Nr)
    
    # 3. Cấu hình thuật toán ABC (Theo Báo cáo Mục 3.3)
    # NP = 50, Limit = 20, MaxIter = 100
    optimizer = ABC_Algorithm(env, NP=50, max_iter=100, limit=20)
    
    # 4. Thực thi
    best_phases, min_nmse, history = optimizer.run()
    
    # 5. Hiển thị kết quả
    print("\n--- KẾT QUẢ ---")
    print(f"NMSE tối thiểu tìm được: {min_nmse:.8f}")
    # print(f"Cấu hình pha tối ưu (radian): {best_phases}")
    
    # 6. Vẽ biểu đồ hội tụ (Giống Hình 2 trong báo cáo)
    plt.figure(figsize=(10, 6))
    plt.plot(history, 'b-', linewidth=2)
    plt.yscale('log') # Sử dụng thang đo logarit để dễ quan sát sự hội tụ về 0
    plt.title('Biểu đồ hội tụ thuật toán ABC gốc cho bài toán SIM-MIMO')
    plt.xlabel('Số vòng lặp (Cycle)')
    plt.ylabel('Hàm mục tiêu (NMSE) - Log Scale')
    plt.grid(True)
    plt.show()