% Generate the synthetic image panels and response cuts for the DSP notes.
% Requires the Signal Processing and Image Processing Toolboxes.
course_dir = fileparts(fileparts(fileparts(mfilename('fullpath'))));
figure_dir = fullfile(course_dir, 'figures', 'mdsp');
if ~isfolder(figure_dir)
    mkdir(figure_dir);
end
save_png = @(image, name) imwrite(image, fullfile(figure_dir, [name '.png']));
[circuit, A, B, target] = synthetic_images();

% Convolve a circuit-like test pattern with two kernels.
rng(1, 'twister');
random_kernel = sign(randn(44));
[x, y] = meshgrid(-10:10);
gaussian = exp(-(x.^2 + y.^2) / (2 * 3^2));
gaussian = gaussian / sum(gaussian(:));
save_png(circuit, 'circuit_target');
save_png(mat2gray(conv2(double(circuit), random_kernel)), 'circuit_random_kernel');
save_png(mat2gray(conv2(double(circuit), gaussian)), 'circuit_gaussian');

% Compare full convolutions of raw and mean-subtracted inputs.
save_png(A, 'convolution_a');
save_png(B, 'convolution_b');
A = double(A);
B = double(B);
save_png(mat2gray(conv2(A, B)), 'convolution_full');
centered = conv2(A - mean2(A), B - mean2(B));
save_png(mat2gray(centered), 'convolution_centered');

% Apply each McClellan design to the target and show the clipped result.
save_png(target, 'mcclellan_target');
normalized = im2double(target);
designs = {
    'bandpass', 'bp', 56, [0 .3 .4 .6 .7 1], [0 0 1 1 0 0];
    'lowpass',  'lp', 76, [0 .2 .25 .6 .7 1], [1 1 1 0 0 0];
    'highpass', 'hp', 56, [0 .35 .4 .6 .7 1], [0 0 0 0 1 1];
};
omega = linspace(0, pi, 241).';
% The cuts follow omega2 = 0 and omega2 = omega1, respectively.
cuts = {'axis', cos(omega); 'diag', -0.5 + cos(omega) + 0.5*cos(omega).^2};
report = fopen(fullfile(figure_dir, 'filters.txt'), 'w');
assert(report ~= -1, 'Could not open the filter response report.');
for k = 1:size(designs, 1)
    [name, abbreviation, order, edges, gains] = designs{k, :};
    prototype = firpm(order, edges, gains);
    kernel = ftrans2(prototype);
    response = @(w) real(freqz(prototype, 1, w) .* exp(1j*w*order/2));
    for c = 1:size(cuts, 1)
        mapped = acos(max(-1, min(1, cuts{c, 2})));
        fprintf(report, '%s_%s:', abbreviation, cuts{c, 1});
        fprintf(report, ' (%.4f,%.4f)', [omega/pi, response(mapped)].');
        fprintf(report, '\n');
    end
    fprintf('%s: %d x %d, H(0,0) = %.4f\n', ...
        name, size(kernel, 1), size(kernel, 2), sum(kernel(:)));

    % Reverse the arguments and retain the raw 0-255 intensity scale.
    clipped = filter2(double(target), kernel, 'full');
    save_png(min(max(clipped, 0), 1), ['mcclellan_' name '_clipped']);

    output = filter2(kernel, normalized);
    if ~strcmp(name, 'lowpass')
        scale = prctile(abs(output(:)), 99.5);
        output = 0.5 + 0.5 * output / scale;  % Zero appears as mid-grey.
    end
    save_png(min(max(output, 0), 1), ['mcclellan_' name]);
end
fclose(report);

function [circuit, A, B, target] = synthetic_images()
% Sharp traces and a tonal ramp expose the different kernel responses.
[x, y] = meshgrid(0:255);
board = 0.22 + 0.14*x/255 + 0.08*y/255;
for n = 1:5
    row = 30 + 40*(n - 1);
    turn = 68 + 27*(n - 1);
    horizontal = abs(y - row) <= 2 & x >= 24 & x <= turn;
    vertical = abs(x - turn) <= 2 & y >= row & y <= row + 18;
    pads = (x - 24).^2 + (y - row).^2 <= 25 | ...
        (x - turn).^2 + (y - row - 18).^2 <= 25;
    board(horizontal | vertical) = 0.76;
    board(pads) = 0.93;
end
board(x >= 207 & x <= 239 & y >= 73 & y <= 190) = 0.11;
circuit = im2uint8(board);

% Positive means dominate the raw convolution of these two patterns.
[x, y] = meshgrid(linspace(-1, 1, 512), linspace(-1, 1, 384));
ellipse = ((x + 0.36)/0.46).^2 + ((y + 0.17)/0.61).^2 <= 1;
stripe_patch = abs(x - 0.43) < 0.30 & abs(y - 0.18) < 0.48;
A = im2uint8(0.49 + 0.16*ellipse - 0.09*stripe_patch + ...
    0.13*stripe_patch.*cos(2*pi*(8*x + 4*y)));

[x, y] = meshgrid(linspace(-1, 1, 312), linspace(-1, 1, 415));
rectangle = abs(x + 0.33) < 0.44 & abs(y - 0.17) < 0.23;
disk = (x - 0.36).^2 + (y + 0.25).^2 <= 0.35^2;
B = im2uint8(0.50 + 0.04*y - 0.15*rectangle + ...
    disk.*(0.13 + 0.12*cos(2*pi*(2*x - 8*y))));

% The lower patches contain low, middle and high horizontal frequencies.
[x, y] = meshgrid(0:255);
chart = 0.30 + 0.23*x/255 + 0.12*y/255;
chart(x > 29 & x < 105 & y > 31 & y < 106) = 0.85;
chart((x - 169).^2 + (y - 70).^2 <= 32^2) = 0.16;
frequencies = [0.06, 0.25, 0.40];
for k = 1:numel(frequencies)
    left = 16 + 80*(k - 1);
    patch = x >= left & x < left + 64 & y >= 144 & y < 228;
    chart(patch) = 0.50 + 0.22*cos(2*pi*frequencies(k)*x(patch));
end
target = im2uint8(chart);
end
