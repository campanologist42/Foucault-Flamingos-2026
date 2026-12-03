% Clear workspace and command window
clear; clc; close all;

% Parameters
g = 9.81;             % gravitational constant
L = 67;               % length of the pendulum
gamma_o_m = 0;        % friction parameter divided by mass
V0 = [1; 0; 0; 0.001];  % initial condition [x0; vx0; y0; vy0]
dt = 0.001;           % integration time step
fig_dt = 1;           % Saves 200,000 points instead of 20,000,000       
t0 = 0;               % initial time
t_end = 1000000;         % end time

% Define the ODE system as an anonymous function passing parameters
ode_func = @(t, V) F(t, V, g, L, gamma_o_m);

% Perform the integration using RK4
[t_list, V_list] = runge_kutta_2nd_order_system(ode_func, V0, t0, t_end, dt, fig_dt);

% Extract x and y trajectories
x_list = V_list(:, 1);
y_list = V_list(:, 3);

% Plot x, y trajectory
figure('Color', 'w');
legend_label = sprintf(['$(x_0, y_0) = (%g, %g)$\n' ...
    '$(\\dot{x}_0, \\dot{y}_0) = (%g, %g)$\n' ...
    '$\\gamma/m = %g$'], ...
    V0(1), V0(3), V0(2), V0(4), gamma_o_m);

plot(x_list, y_list, 'LineWidth', 1.2, 'DisplayName', legend_label);

% Formatting the plot
ax = gca;
ax.FontSize = 14;
xlabel('x', 'FontSize', 20);
ylabel('y', 'FontSize', 20);
legend('Location', 'northwest', 'FontSize', 14, 'Interpreter', 'latex');
grid on;

% Keep equal aspect ratio and add small margins around the data
axis equal;
axis padded; % Adds ~7% margin around data (MATLAB R2021a+)

drawnow;
script_folder = fileparts(mfilename('fullpath'));

% Export directly to PDF for Overleaf
output_path = fullfile(script_folder, 'Pendulum_Q3_Problem_1000000.pdf');
exportgraphics(gcf, output_path, 'ContentType', 'vector');


% --- Local Functions ---

function eq = F(~, V, g, L, gamma_o_m)
eq = zeros(4, 1);
x  = V(1);
vx = V(2);
y  = V(3);
vy = V(4);

common_term = (L^2 * (vx^2 + vy^2) - (x*vy - y*vx)^2) / (L^2 - x^2 - y^2);
sqrt_term = sqrt(L^2 - x^2 - y^2);

eq(1) = vx;
eq(2) = -(x / L^2) * common_term - (g / L^2) * x * sqrt_term - gamma_o_m * abs(vx) * vx;
eq(3) = vy;
eq(4) = -(y / L^2) * common_term - (g / L^2) * y * sqrt_term - gamma_o_m * abs(vy) * vy;
end

function [t_list, V_list] = runge_kutta_2nd_order_system(F, V0, t0, t_end, dt, fig_dt)
% Ensure V0 is a column vector
V = V0(:);
t = t0;

% Preallocate arrays for speed (1,000,000 steps in MATLAB is much faster preallocated)
num_steps = round((t_end - t0) / dt);
save_interval = max(1, round(fig_dt / dt));
num_saves = floor(num_steps / save_interval) + 1;

t_list = zeros(num_saves, 1);
V_list = zeros(num_saves, length(V));

% Save initial state
save_idx = 1;
t_list(save_idx) = t;
V_list(save_idx, :) = V';

% Main RK4 integration loop
for step = 1:num_steps
    k1 = F(t, V);
    k2 = F(t + 0.5*dt, V + 0.5*dt*k1);
    k3 = F(t + 0.5*dt, V + 0.5*dt*k2);
    k4 = F(t + dt, V + dt*k3);

    V = V + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4);
    t = t + dt;

    if mod(step, save_interval) == 0
        save_idx = save_idx + 1;
        t_list(save_idx) = t;
        V_list(save_idx, :) = V';
    end
end

% Trim unused preallocated rows if any
t_list = t_list(1:save_idx);
V_list = V_list(1:save_idx, :);
end
