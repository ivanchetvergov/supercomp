#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <utility>
#include <string>
#include <vector>

#ifdef USE_MPI
#include <mpi.h>
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {
constexpr int input_count = 28;
constexpr int layer_count = 4;
constexpr std::array<int, layer_count + 1> layer_sizes{28, 128, 64, 32, 1};
constexpr int max_layer_width = 128;

constexpr int layer_weight_offset(int layer) {
    int offset = 0;
    for (int index = 0; index < layer; ++index)
        offset += layer_sizes[index] * layer_sizes[index + 1] + layer_sizes[index + 1];
    return offset;
}

constexpr int layer_bias_offset(int layer) {
    return layer_weight_offset(layer) + layer_sizes[layer] * layer_sizes[layer + 1];
}

constexpr int count_parameters() {
    int count = 0;
    for (int layer = 0; layer < layer_count; ++layer)
        count += layer_sizes[layer] * layer_sizes[layer + 1] + layer_sizes[layer + 1];
    return count;
}

constexpr int parameter_count = count_parameters();
constexpr int value_count = parameter_count + 1;
constexpr int loss_index = 0;
constexpr int gradient_index = 1;
constexpr int default_trial_count = 9;

struct Dataset {
    std::vector<double> features;
    std::vector<double> labels;
    std::size_t size() const { return labels.size(); }
};

struct Model {
    std::array<double, parameter_count> parameters{};
};

struct Partial {
    double loss = 0.0;
    std::array<double, parameter_count> gradient{};
};

// разбирает csv-поле и возвращает указатель на следующий столбец
const char* parse_number(const char* cursor, double& value) {
    char* end = nullptr;
    value = std::strtod(cursor, &end);
    if (end == cursor) throw std::runtime_error("не удалось прочитать число в csv");
    return *end == ',' ? end + 1 : end;
}

// загружает первые max_rows объектов из csv: метка идет первой, затем 28 признаков
Dataset load_dataset(const std::string& path, std::size_t max_rows) {
    std::ifstream input(path);
    if (!input) throw std::runtime_error("не удалось открыть файл: " + path);

    Dataset data;
    data.features.reserve(max_rows * input_count);
    data.labels.reserve(max_rows);
    std::string line;
    std::array<long double, input_count> sums{};
    std::array<long double, input_count> squares{};

    while (data.size() < max_rows && std::getline(input, line)) {
        if (line.empty()) continue;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        const char* cursor = line.c_str();
        double label = 0.0;
        cursor = parse_number(cursor, label);
        if (label != 0.0 && label != 1.0) throw std::runtime_error("метка должна быть 0 или 1");
        data.labels.push_back(label);
        for (int feature = 0; feature < input_count; ++feature) {
            double value = 0.0;
            cursor = parse_number(cursor, value);
            data.features.push_back(value);
            sums[feature] += value;
            squares[feature] += static_cast<long double>(value) * value;
        }
        if (*cursor != '\0') throw std::runtime_error("в строке csv лишние столбцы");
    }

    if (data.size() == 0) throw std::runtime_error("в csv нет строк с данными");
    const long double count = data.size();
    std::array<double, input_count> means{};
    std::array<double, input_count> scales{};
    for (int feature = 0; feature < input_count; ++feature) {
        means[feature] = static_cast<double>(sums[feature] / count);
        const long double variance = squares[feature] / count - means[feature] * means[feature];
        scales[feature] = std::sqrt(std::max(0.0, static_cast<double>(variance)));
        if (scales[feature] < 1e-12) scales[feature] = 1.0;
    }
    for (std::size_t row = 0; row < data.size(); ++row) {
        for (int feature = 0; feature < input_count; ++feature) {
            double& value = data.features[row * input_count + feature];
            value = (value - means[feature]) / scales[feature];
        }
    }
    return data;
}

// создает одни и те же начальные веса на всех процессах
Model make_model() {
    Model model;
    std::mt19937_64 generator(20261121);
    for (int layer = 0; layer < layer_count; ++layer) {
        const int fan_in = layer_sizes[layer];
        const int fan_out = layer_sizes[layer + 1];
        const double limit = std::sqrt(6.0 / (fan_in + fan_out));
        std::uniform_real_distribution<double> distribution(-limit, limit);
        const int begin = layer_weight_offset(layer);
        const int end = layer_bias_offset(layer);
        for (int index = begin; index < end; ++index)
            model.parameters[index] = distribution(generator);
    }
    return model;
}

// добавляет вклад одного объекта в loss и градиенты всех весов
void add_sample(const Dataset& data, std::size_t row, const Model& model, Partial& partial) {
    std::array<std::array<double, max_layer_width>, layer_count> preactivation{};
    std::array<std::array<double, max_layer_width>, layer_count> activation{};
    const double* x = data.features.data() + row * input_count;

    for (int layer = 0; layer < layer_count; ++layer) {
        const int fan_in = layer_sizes[layer];
        const int fan_out = layer_sizes[layer + 1];
        const int weights = layer_weight_offset(layer);
        const int biases = layer_bias_offset(layer);
        for (int output = 0; output < fan_out; ++output) {
            double value = model.parameters[biases + output];
            for (int input = 0; input < fan_in; ++input) {
                const double input_value = layer == 0
                    ? x[input] : activation[layer - 1][input];
                value += input_value * model.parameters[weights + input * fan_out + output];
            }
            preactivation[layer][output] = value;
            activation[layer][output] = layer + 1 == layer_count
                ? value : std::max(0.0, value);
        }
    }

    const double logit = preactivation[layer_count - 1][0];
    const double label = data.labels[row];
    const double probability = logit >= 0.0
        ? 1.0 / (1.0 + std::exp(-logit))
        : std::exp(logit) / (1.0 + std::exp(logit));

    // эта форма бинарной кросс-энтропии устойчива при больших значениях logit
    partial.loss += std::max(logit, 0.0) - logit * label + std::log1p(std::exp(-std::abs(logit)));

    std::array<std::array<double, max_layer_width>, layer_count> delta{};
    delta[layer_count - 1][0] = probability - label;
    for (int layer = layer_count - 1; layer >= 0; --layer) {
        const int fan_in = layer_sizes[layer];
        const int fan_out = layer_sizes[layer + 1];
        const int weights = layer_weight_offset(layer);
        const int biases = layer_bias_offset(layer);

        for (int input = 0; input < fan_in; ++input) {
            if (layer > 0) {
                double propagated = 0.0;
                for (int output = 0; output < fan_out; ++output)
                    propagated += model.parameters[weights + input * fan_out + output]
                                  * delta[layer][output];
                delta[layer - 1][input] = preactivation[layer - 1][input] > 0.0
                    ? propagated : 0.0;
            }
        }

        for (int output = 0; output < fan_out; ++output) {
            partial.gradient[biases + output] += delta[layer][output];
            for (int input = 0; input < fan_in; ++input) {
                const double input_value = layer == 0
                    ? x[input] : activation[layer - 1][input];
                partial.gradient[weights + input * fan_out + output]
                    += input_value * delta[layer][output];
            }
        }
    }
}

// складывает частичные суммы и делит их на число объектов
void add_partial(Partial& total, const Partial& part) {
    total.loss += part.loss;
    for (std::size_t index = 0; index < total.gradient.size(); ++index)
        total.gradient[index] += part.gradient[index];
}

void divide(Partial& total, std::size_t count) {
    const double inverse = 1.0 / static_cast<double>(count);
    total.loss *= inverse;
    for (double& value : total.gradient) value *= inverse;
}

// считает участок датасета одним или несколькими потоками
Partial compute_local(const Dataset& data, const Model& model, std::size_t begin,
                     std::size_t end, bool use_openmp) {
#ifndef _OPENMP
    (void)use_openmp;
#else
    if (use_openmp) {
        std::vector<Partial> partials(omp_get_max_threads());
#pragma omp parallel
        {
            const int thread = omp_get_thread_num();
#pragma omp for schedule(static)
            for (std::size_t index = begin; index < end; ++index)
                add_sample(data, index, model, partials[thread]);
        }
        Partial total;
        for (const Partial& part : partials) add_partial(total, part);
        return total;
    }
#endif
    Partial total;
    for (std::size_t index = begin; index < end; ++index)
        add_sample(data, index, model, total);
    return total;
}

std::vector<double> pack(const Partial& partial) {
    std::vector<double> values(value_count);
    values[loss_index] = partial.loss;
    std::copy(partial.gradient.begin(), partial.gradient.end(),
              values.begin() + gradient_index);
    return values;
}

Partial unpack(const std::vector<double>& values) {
    Partial partial;
    partial.loss = values[loss_index];
    std::copy(values.begin() + gradient_index, values.end(), partial.gradient.begin());
    return partial;
}

// вычисляет последовательный эталон и преобразует значения для сравнения
std::vector<double> reference_result(const Dataset& data, const Model& model) {
    Partial total = compute_local(data, model, 0, data.size(), false);
    divide(total, data.size());
    return pack(total);
}

// возвращает медиану измеренных длительностей
double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    return (values[(values.size() - 1) / 2] + values[values.size() / 2]) / 2;
}
} // namespace

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "";
    const bool use_openmp = mode == "omp" || mode == "hybrid";
#ifdef USE_MPI
    const int required = use_openmp ? MPI_THREAD_FUNNELED : MPI_THREAD_SINGLE;
    int provided = MPI_THREAD_SINGLE;
    MPI_Init_thread(&argc, &argv, required, &provided);
    int rank = 0;
    int process_count = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &process_count);
#else
    const int rank = 0;
    const int process_count = 1;
#endif
    try {
        if (argc < 3) throw std::runtime_error(
            "использование: mlp_bench <seq|omp|mpi|hybrid> <csv> [число_строк] [число_замеров]");
        const std::string path = argv[2];
        const std::size_t max_rows = argc >= 4 ? std::stoull(argv[3]) : 1000000;
        const int trial_count = argc >= 5 ? std::stoi(argv[4]) : default_trial_count;
        if (trial_count < 1) throw std::runtime_error("число замеров должно быть положительным");
        const bool use_mpi = mode == "mpi" || mode == "hybrid";
        if (mode != "seq" && mode != "omp" && mode != "mpi" && mode != "hybrid")
            throw std::runtime_error("неизвестный режим: " + mode);
        if (!use_mpi && process_count != 1)
            throw std::runtime_error("режим seq/omp запускается с одним MPI-процессом");
#ifndef USE_MPI
        if (use_mpi) throw std::runtime_error("соберите программу с -DUSE_MPI и mpicxx для режима mpi/hybrid");
#else
        if (provided < required) throw std::runtime_error("MPI не поддерживает требуемый уровень многопоточности");
#endif
#ifndef _OPENMP
        if (use_openmp) throw std::runtime_error("соберите программу с поддержкой OpenMP для режима omp/hybrid");
#endif
        Dataset data = load_dataset(path, max_rows);
        const Model model = make_model();
        std::vector<double> reference(value_count);
        if (rank == 0) reference = reference_result(data, model);
#ifdef USE_MPI
        MPI_Bcast(reference.data(), value_count, MPI_DOUBLE, 0, MPI_COMM_WORLD);
#endif

        const std::size_t begin = data.size() * static_cast<std::size_t>(rank) /
                                  static_cast<std::size_t>(process_count);
        const std::size_t end = data.size() * static_cast<std::size_t>(rank + 1) /
                                static_cast<std::size_t>(process_count);
        std::vector<double> timings;
        std::vector<double> final_values(value_count);

        for (int trial = -1; trial < trial_count; ++trial) {
#ifdef USE_MPI
            if (use_mpi) MPI_Barrier(MPI_COMM_WORLD);
#endif
            const auto start = std::chrono::steady_clock::now();
            Partial local = compute_local(data, model, begin, end, use_openmp);
            std::vector<double> local_values = pack(local);
#ifdef USE_MPI
            if (use_mpi) {
                std::vector<double> reduced(rank == 0 ? value_count : 0);
                MPI_Reduce(local_values.data(), reduced.data(), value_count, MPI_DOUBLE,
                           MPI_SUM, 0, MPI_COMM_WORLD);
                if (rank == 0) final_values = std::move(reduced);
            } else {
                final_values = std::move(local_values);
            }
#else
            final_values = std::move(local_values);
#endif
#ifdef USE_MPI
            if (use_mpi) MPI_Barrier(MPI_COMM_WORLD);
#endif
            const auto stop = std::chrono::steady_clock::now();
            if (trial >= 0) timings.push_back(std::chrono::duration<double>(stop - start).count());
        }

        if (rank == 0) {
            Partial result = unpack(final_values);
            divide(result, data.size());
            final_values = pack(result);
            double max_error = 0.0;
            for (int i = 0; i < value_count; ++i)
                max_error = std::max(max_error, std::abs(final_values[i] - reference[i]));
#ifdef _OPENMP
            const int thread_count = use_openmp ? omp_get_max_threads() : 1;
#else
            const int thread_count = 1;
#endif
            std::cout << std::setprecision(12)
                      << "mode=" << mode << '\n'
                      << "samples=" << data.size() << '\n'
                      << "features=" << input_count << '\n'
                      << "layers=28,128,64,32,1\n"
                      << "parameters=" << parameter_count << '\n'
                      << "trials=" << trial_count << '\n'
                      << "processes=" << process_count << '\n'
                      << "threads_per_process=" << thread_count << '\n'
                      << "loss=" << final_values[loss_index] << '\n'
                      << "max_abs_error=" << max_error << '\n'
                      << "median_seconds=" << median(timings) << '\n'
                      << "min_seconds=" << *std::min_element(timings.begin(), timings.end()) << '\n'
                      << "max_seconds=" << *std::max_element(timings.begin(), timings.end()) << '\n';
        }
#ifdef USE_MPI
        MPI_Finalize();
#endif
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "ошибка: " << error.what() << '\n';
#ifdef USE_MPI
        MPI_Abort(MPI_COMM_WORLD, 1);
#endif
        return 1;
    }
}
