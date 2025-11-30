import numpy as np
import random
import copy

class GbestGuidedABC:
    def __init__(self, objective_func, bounds, pop_size=30, max_iter=100, limit=50):

        self.func = objective_func
        self.bounds = np.array(bounds)
        self.dim = len(bounds)
        self.pop_size = pop_size
        self.max_iter = max_iter
        self.limit = limit
        
        # Tham số C cho GABC 
        self.C_max = 1.5 

        # Khởi tạo quần thể
        self.population = self._init_population()
        self.fitness = np.array([self._calculate_fitness(ind) for ind in self.population])
        self.costs = np.array([self.func(ind) for ind in self.population])
        self.trials = np.zeros(self.pop_size) # Đếm số lần không cải thiện
        
        # Tìm Global Best ban đầu (T_best)
        best_idx = np.argmin(self.costs)
        self.gbest_solution = copy.deepcopy(self.population[best_idx])
        self.gbest_cost = self.costs[best_idx]

    def _init_population(self):
        """Khởi tạo ngẫu nhiên các giải pháp trong miền giá trị."""
        pop = np.zeros((self.pop_size, self.dim))
        for i in range(self.dim):
            pop[:, i] = np.random.uniform(self.bounds[i][0], self.bounds[i][1], self.pop_size)
        return pop

    def _calculate_fitness(self, solution):
        """Chuyển đổi giá trị hàm mục tiêu sang độ thích nghi (fitness)."""
        cost = self.func(solution)
        if cost >= 0:
            return 1 / (1 + cost)
        else:
            return 1 + abs(cost)

    def _gabc_search_equation(self, current_idx):
        """
        Thực hiện phương trình tìm kiếm cải tiến của GABC (Mục 3.2.2) [cite: 190-193].
        v_ij = x_ij + phi*(x_ij - x_kj) + psi*(x_best_j - x_ij)
        """
        # Chọn ngẫu nhiên một người hàng xóm k khác i
        neighbor_idx = current_idx
        while neighbor_idx == current_idx:
            neighbor_idx = random.randint(0, self.pop_size - 1)
        
        # Chọn ngẫu nhiên một chiều j để biến đổi
        j = random.randint(0, self.dim - 1)
        
        # Tạo giải pháp mới v
        new_solution = copy.deepcopy(self.population[current_idx])
        
        phi = random.uniform(-1, 1)  
        psi = random.uniform(0, self.C_max) 
        
        # Áp dụng công thức
        x_ij = self.population[current_idx][j]
        x_kj = self.population[neighbor_idx][j]
        x_best_j = self.gbest_solution[j]
        
        v_ij = x_ij + phi * (x_ij - x_kj) + psi * (x_best_j - x_ij)
        
        # Đảm bảo nằm trong biên
        v_ij = max(self.bounds[j][0], min(self.bounds[j][1], v_ij))
        new_solution[j] = v_ij
        
        return new_solution

    def _greedy_selection(self, idx, new_solution):
        """So sánh và giữ lại giải pháp tốt hơn."""
        new_cost = self.func(new_solution)
        new_fitness = self._calculate_fitness(new_solution) if new_cost >=0 else 1+abs(new_cost) # simplified logic reuse

        if new_fitness > self.fitness[idx]:
            self.population[idx] = new_solution
            self.fitness[idx] = new_fitness
            self.costs[idx] = new_cost
            self.trials[idx] = 0 # Reset bộ đếm nếu cải thiện
        else:
            self.trials[idx] += 1 # Tăng bộ đếm nếu không cải thiện

    def solve(self):
        for it in range(self.max_iter):
            #  Ong thợ
            # Sử dụng công thức GABC
            for i in range(self.pop_size):
                new_sol = self._gabc_search_equation(i)
                self._greedy_selection(i, new_sol)

            #Ong quan sát
            # Tính xác suất chọn dựa trên Fitness [cite: 157]
            total_fitness = np.sum(self.fitness)
            probs = self.fitness / total_fitness
            
            # Ong quan sát chọn nguồn thức ăn dựa trên xác suất
            # Trong thực tế lập trình, ta lặp qua số lượng ong quan sát (thường = pop_size)
            i = 0
            t = 0
            while t < self.pop_size:
                if random.random() < probs[i]:
                    t += 1
                    # Ong quan sát cũng dùng công thức tìm kiếm (GABC áp dụng cho cả bước này)
                    new_sol = self._gabc_search_equation(i)
                    self._greedy_selection(i, new_sol)
                i = (i + 1) % self.pop_size

            #Cập nhật Global Best sau mỗi vòng lặp
            # GABC cần cập nhật Gbest liên tục để dẫn đường chính xác
            current_best_idx = np.argmin(self.costs)
            if self.costs[current_best_idx] < self.gbest_cost:
                self.gbest_cost = self.costs[current_best_idx]
                self.gbest_solution = copy.deepcopy(self.population[current_best_idx])
                # print(f"Iter {it}: Found new Best Cost = {self.gbest_cost}")

            #Ong trinh sát
            # Kiểm tra xem có nguồn nào vượt quá limit không
            max_trials_idx = np.argmax(self.trials)
            if self.trials[max_trials_idx] > self.limit:
                # Tạo nguồn thức ăn mới hoàn toàn ngẫu nhiên [cite: 164]
                new_random_sol = np.zeros(self.dim)
                for j in range(self.dim):
                    new_random_sol[j] = self.bounds[j][0] + random.random() * (self.bounds[j][1] - self.bounds[j][0])
                
                self.population[max_trials_idx] = new_random_sol
                self.costs[max_trials_idx] = self.func(new_random_sol)
                self.fitness[max_trials_idx] = (1/(1+self.costs[max_trials_idx])) if self.costs[max_trials_idx] >=0 else (1+abs(self.costs[max_trials_idx]))
                self.trials[max_trials_idx] = 0

        return self.gbest_solution, self.gbest_cost


# Định nghĩa hàm mục tiêu
def sphere_function(x):
    return sum(x**2)

if __name__ == "__main__":
    # Cấu hình bài toán
    DIMENSIONS = 5
    BOUNDS = [(-100, 100)] * DIMENSIONS # Giới hạn từ -100 đến 100 cho mỗi chiều
    
    # Khởi tạo thuật toán GABC
    optimizer = GbestGuidedABC(
        objective_func=sphere_function,
        bounds=BOUNDS,
        pop_size=40,    # Số lượng ong
        max_iter=500,  # Số vòng lặp
        limit=20        # Giới hạn thử (Scout limit)
    )
    
    best_solution, best_cost = optimizer.solve()
    
    print("KẾT QUẢ TỐI ƯU (GABC)")
    print(f"Hàm mục tiêu: Sphere Function (D={DIMENSIONS})")
    print(f"Nghiệm tốt nhất (x): {np.round(best_solution, 5)}")
    print(f"Chi phí tốt nhất (Cost): {best_cost}")