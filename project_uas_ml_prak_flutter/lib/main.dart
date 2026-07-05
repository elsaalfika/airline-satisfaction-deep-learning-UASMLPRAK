import 'package:flutter/material.dart';
import 'package:http/http.dart' as http;
import 'dart:convert';

void main() => runApp(const FlightSatisfactionApp());

class FlightSatisfactionApp extends StatelessWidget {
  const FlightSatisfactionApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'Flight Satisfaction AI',
      debugShowCheckedModeBanner: false,
      theme: ThemeData(
        useMaterial3: true,
        scaffoldBackgroundColor: const Color(0xFFFFF8F0),
        colorScheme: ColorScheme.fromSeed(
          seedColor: const Color(0xFFFF6B6B),
          primary: const Color(0xFFFF6B6B),
          secondary: const Color(0xFF4ECDC4),
          tertiary: const Color(0xFFFFD93D),
        ),
      ),
      home: const PredictionWizard(),
    );
  }
}

class PredictionWizard extends StatefulWidget {
  const PredictionWizard({super.key});

  @override
  State<PredictionWizard> createState() => _PredictionWizardState();
}

class _PredictionWizardState extends State<PredictionWizard> {
  // Sama seperti sebelumnya - sesuaikan jika backend berjalan di alamat lain
  final String apiUrl = "http://127.0.0.1:5001/predict";

  final PageController _pageController = PageController();
  int _currentStep = 0;
  final int _totalSteps = 4;

  // ---- Form state (key & tipe data sengaja sama persis dengan versi lama) ----
  String gender = "Male";
  String customerType = "Loyal Customer";
  String typeOfTravel = "Business travel";
  String flightClass = "Business";
  double age = 35;
  double flightDistance = 600;
  double departureDelay = 10;
  double arrivalDelay = 9;
  String selectedModel = "MLP";

  bool isLoading = false;
  String? predictionLabel;
  double? predictionProbability;
  String? errorMessage;

  final Map<String, int> ratings = {
    "Inflight wifi service": 4,
    "Departure/Arrival time convenient": 4,
    "Ease of Online booking": 4,
    "Gate location": 4,
    "Food and drink": 4,
    "Online boarding": 4,
    "Seat comfort": 4,
    "Inflight entertainment": 4,
    "On-board service": 4,
    "Leg room service": 4,
    "Baggage handling": 4,
    "Checkin service": 4,
    "Inflight service": 4,
    "Cleanliness": 4,
  };

  final List<String> stepTitles = ["Profil", "Penerbangan", "Layanan", "Hasil"];
  final List<IconData> stepIcons = [
    Icons.person_rounded,
    Icons.flight_rounded,
    Icons.star_rounded,
    Icons.insights_rounded,
  ];

  void _nextStep() {
    if (_currentStep < _totalSteps - 1) {
      setState(() => _currentStep++);
      _pageController.animateToPage(
        _currentStep,
        duration: const Duration(milliseconds: 350),
        curve: Curves.easeInOut,
      );
    }
  }

  void _prevStep() {
    if (_currentStep > 0) {
      setState(() => _currentStep--);
      _pageController.animateToPage(
        _currentStep,
        duration: const Duration(milliseconds: 350),
        curve: Curves.easeInOut,
      );
    }
  }

  Future<void> _submitPrediction() async {
    setState(() {
      isLoading = true;
      errorMessage = null;
      predictionLabel = null;
    });

    // Payload JSON persis sama dengan versi sebelumnya -> backend Flask tidak perlu diubah
    final Map<String, dynamic> inputs = {
      "Gender": gender,
      "Customer Type": customerType,
      "Type of Travel": typeOfTravel,
      "Class": flightClass,
      "Age": age,
      "Flight Distance": flightDistance,
      "Departure Delay in Minutes": departureDelay,
      "Arrival Delay in Minutes": arrivalDelay,
    };
    ratings.forEach((key, value) => inputs[key] = value.toDouble());

    try {
      final response = await http.post(
        Uri.parse(apiUrl),
        headers: {"Content-Type": "application/json"},
        body: jsonEncode({"model": selectedModel, "inputs": inputs}),
      );

      if (response.statusCode == 200) {
        final data = jsonDecode(response.body);
        if (data["status"] == "success") {
          setState(() {
            predictionLabel = data["prediction"];
            predictionProbability = (data["probability"] as num).toDouble() * 100;
          });
        } else {
          setState(() => errorMessage = "Backend error: ${data["message"]}");
        }
      } else {
        setState(() => errorMessage = "Server error (${response.statusCode})");
      }
    } catch (e) {
      setState(() => errorMessage = "Gagal terhubung ke server. Pastikan backend aktif.");
    } finally {
      setState(() => isLoading = false);
    }
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      body: SafeArea(
        child: Column(
          children: [
            _buildHeader(),
            _buildStepIndicator(),
            Expanded(
              child: PageView(
                controller: _pageController,
                physics: const NeverScrollableScrollPhysics(),
                children: [
                  _buildProfileStep(),
                  _buildFlightStep(),
                  _buildRatingStep(),
                  _buildResultStep(),
                ],
              ),
            ),
            _buildBottomBar(),
          ],
        ),
      ),
    );
  }

  // ---------------------------------------------------------------------
  // HEADER & STEP INDICATOR
  // ---------------------------------------------------------------------
  Widget _buildHeader() {
    return Container(
      padding: const EdgeInsets.fromLTRB(24, 20, 24, 16),
      decoration: const BoxDecoration(
        gradient: LinearGradient(
          colors: [Color(0xFFFF6B6B), Color(0xFFFFA36B)],
          begin: Alignment.topLeft,
          end: Alignment.bottomRight,
        ),
        borderRadius: BorderRadius.only(
          bottomLeft: Radius.circular(28),
          bottomRight: Radius.circular(28),
        ),
      ),
      child: Row(
        children: [
          Container(
            padding: const EdgeInsets.all(10),
            decoration: BoxDecoration(
              color: Colors.white.withOpacity(0.25),
              borderRadius: BorderRadius.circular(14),
            ),
            child: const Icon(Icons.flight_takeoff_rounded, color: Colors.white, size: 26),
          ),
          const SizedBox(width: 12),
          const Expanded(
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Text(
                  "Flight Satisfaction AI",
                  style: TextStyle(color: Colors.white, fontSize: 18, fontWeight: FontWeight.bold),
                ),
                Text(
                  "Prediksi kepuasan penumpang",
                  style: TextStyle(color: Colors.white70, fontSize: 12),
                ),
              ],
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildStepIndicator() {
    return Padding(
      padding: const EdgeInsets.symmetric(horizontal: 24, vertical: 16),
      child: Row(
        children: List.generate(_totalSteps, (index) {
          final bool active = index <= _currentStep;
          final bool isLast = index == _totalSteps - 1;
          return Expanded(
            child: Row(
              children: [
                CircleAvatar(
                  radius: 18,
                  backgroundColor: active ? const Color(0xFF4ECDC4) : const Color(0xFFE8E8E8),
                  child: Icon(stepIcons[index], size: 18, color: active ? Colors.white : Colors.grey),
                ),
                if (!isLast)
                  Expanded(
                    child: Container(
                      height: 3,
                      margin: const EdgeInsets.symmetric(horizontal: 4),
                      color: index < _currentStep ? const Color(0xFF4ECDC4) : const Color(0xFFE8E8E8),
                    ),
                  ),
              ],
            ),
          );
        }),
      ),
    );
  }

  // ---------------------------------------------------------------------
  // REUSABLE PIECES
  // ---------------------------------------------------------------------
  Widget _stepCard({required String title, required List<Widget> children}) {
    return SingleChildScrollView(
      padding: const EdgeInsets.fromLTRB(20, 8, 20, 20),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Text(
            title,
            style: const TextStyle(fontSize: 20, fontWeight: FontWeight.bold, color: Color(0xFF3A3A3A)),
          ),
          const SizedBox(height: 16),
          ...children,
        ],
      ),
    );
  }

  Widget _choiceChips(
    String label,
    List<String> options,
    String selected,
    ValueChanged<String> onSelected, {
    Map<String, IconData>? icons,
  }) {
    return Padding(
      padding: const EdgeInsets.only(bottom: 18),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Text(label, style: const TextStyle(fontSize: 13, fontWeight: FontWeight.w600, color: Colors.black54)),
          const SizedBox(height: 8),
          Wrap(
            spacing: 8,
            runSpacing: 8,
            children: options.map((opt) {
              final bool sel = opt == selected;
              return ChoiceChip(
                label: Text(opt),
                avatar: icons != null && icons[opt] != null
                    ? Icon(icons[opt], size: 16, color: sel ? Colors.white : const Color(0xFFFF6B6B))
                    : null,
                selected: sel,
                onSelected: (_) => onSelected(opt),
                selectedColor: const Color(0xFFFF6B6B),
                backgroundColor: const Color(0xFFFFF0EC),
                labelStyle: TextStyle(
                  color: sel ? Colors.white : const Color(0xFF3A3A3A),
                  fontWeight: FontWeight.w600,
                ),
                shape: RoundedRectangleBorder(
                  borderRadius: BorderRadius.circular(20),
                  side: BorderSide.none,
                ),
                padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 6),
              );
            }).toList(),
          ),
        ],
      ),
    );
  }

  Widget _sliderField(
    String label,
    double value,
    double min,
    double max,
    ValueChanged<double> onChanged, {
    String unit = "",
  }) {
    final double displayValue = value.clamp(min, max);
    final bool exceedsMax = value > max;

    return Padding(
      padding: const EdgeInsets.only(bottom: 18),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Row(
            mainAxisAlignment: MainAxisAlignment.spaceBetween,
            children: [
              Text(label, style: const TextStyle(fontSize: 13, fontWeight: FontWeight.w600, color: Colors.black54)),
              GestureDetector(
                onTap: () => _showManualInputDialog(label, value, unit, onChanged),
                child: Container(
                  padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 4),
                  decoration: BoxDecoration(
                    color: exceedsMax
                        ? const Color(0xFFFFD93D).withOpacity(0.25)
                        : const Color(0xFF4ECDC4).withOpacity(0.15),
                    borderRadius: BorderRadius.circular(10),
                    border: Border.all(
                      color: exceedsMax ? const Color(0xFFCC9900) : Colors.transparent,
                      width: 1,
                    ),
                  ),
                  child: Row(
                    mainAxisSize: MainAxisSize.min,
                    children: [
                      Text(
                        "${value.round()}$unit",
                        style: TextStyle(
                          color: exceedsMax ? const Color(0xFF8A6D00) : const Color(0xFF1E9187),
                          fontWeight: FontWeight.bold,
                          fontSize: 13,
                        ),
                      ),
                      const SizedBox(width: 4),
                      Icon(
                        Icons.edit_rounded,
                        size: 13,
                        color: exceedsMax ? const Color(0xFF8A6D00) : const Color(0xFF1E9187),
                      ),
                    ],
                  ),
                ),
              ),
            ],
          ),
          SliderTheme(
            data: SliderTheme.of(context).copyWith(
              activeTrackColor: const Color(0xFF4ECDC4),
              inactiveTrackColor: const Color(0xFFE0F5F3),
              thumbColor: const Color(0xFF4ECDC4),
              overlayColor: const Color(0xFF4ECDC4).withOpacity(0.2),
            ),
            child: Slider(
              value: displayValue,
              min: min,
              max: max,
              onChanged: onChanged,
            ),
          ),
          if (exceedsMax)
            Padding(
              padding: const EdgeInsets.only(top: 4),
              child: Text(
                "Nilai di luar rentang geser (${max.round()}$unit) - diisi manual",
                style: const TextStyle(fontSize: 11, color: Color(0xFF8A6D00), fontStyle: FontStyle.italic),
              ),
            ),
        ],
      ),
    );
  }

  Future<void> _showManualInputDialog(
    String label,
    double currentValue,
    String unit,
    ValueChanged<double> onChanged,
  ) async {
    final TextEditingController controller = TextEditingController(text: currentValue.round().toString());
    await showDialog(
      context: context,
      builder: (context) {
        return AlertDialog(
          shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(16)),
          title: Text(label, style: const TextStyle(fontSize: 16, fontWeight: FontWeight.bold)),
          content: TextField(
            controller: controller,
            keyboardType: TextInputType.number,
            autofocus: true,
            decoration: InputDecoration(
              suffixText: unit.trim(),
              border: OutlineInputBorder(borderRadius: BorderRadius.circular(10)),
            ),
          ),
          actions: [
            TextButton(
              onPressed: () => Navigator.pop(context),
              child: const Text("Batal"),
            ),
            ElevatedButton(
              style: ElevatedButton.styleFrom(backgroundColor: const Color(0xFF4ECDC4), foregroundColor: Colors.white),
              onPressed: () {
                final double? parsed = double.tryParse(controller.text);
                if (parsed != null && parsed >= 0) {
                  onChanged(parsed);
                }
                Navigator.pop(context);
              },
              child: const Text("Simpan"),
            ),
          ],
        );
      },
    );
  }

  Widget _starRating(String label, int value, ValueChanged<int> onChanged) {
    return Padding(
      padding: const EdgeInsets.only(bottom: 14),
      child: Row(
        children: [
          Expanded(
            child: Text(
              label,
              style: const TextStyle(fontSize: 13.5, color: Color(0xFF3A3A3A), fontWeight: FontWeight.w500),
            ),
          ),
          Row(
            children: List.generate(5, (i) {
              final int starValue = i + 1;
              return GestureDetector(
                onTap: () => onChanged(starValue),
                child: Padding(
                  padding: const EdgeInsets.symmetric(horizontal: 1),
                  child: Icon(
                    starValue <= value ? Icons.star_rounded : Icons.star_border_rounded,
                    color: const Color(0xFFFFD93D),
                    size: 22,
                  ),
                ),
              );
            }),
          ),
        ],
      ),
    );
  }

  // ---------------------------------------------------------------------
  // STEP 1: PROFIL
  // ---------------------------------------------------------------------
  Widget _buildProfileStep() {
    return _stepCard(
      title: "Profil Penumpang",
      children: [
        _choiceChips("Jenis Kelamin", ["Male", "Female"], gender, (v) => setState(() => gender = v)),
        _choiceChips(
          "Tipe Pelanggan",
          ["Loyal Customer", "disloyal Customer"],
          customerType,
          (v) => setState(() => customerType = v),
        ),
        _choiceChips(
          "Tipe Perjalanan",
          ["Business travel", "Personal Travel"],
          typeOfTravel,
          (v) => setState(() => typeOfTravel = v),
        ),
        _choiceChips(
          "Kelas Penerbangan",
          ["Eco", "Eco Plus", "Business"],
          flightClass,
          (v) => setState(() => flightClass = v),
        ),
        _sliderField("Usia", age, 7, 85, (v) => setState(() => age = v), unit: " th"),
      ],
    );
  }

  // ---------------------------------------------------------------------
  // STEP 2: DETAIL PENERBANGAN
  // ---------------------------------------------------------------------
  Widget _buildFlightStep() {
    return _stepCard(
      title: "Detail Penerbangan",
      children: [
        _sliderField(
          "Jarak Penerbangan",
          flightDistance,
          0,
          5000,
          (v) => setState(() => flightDistance = v),
          unit: " mil",
        ),
        _sliderField(
          "Keterlambatan Keberangkatan",
          departureDelay,
          0,
          200,
          (v) => setState(() => departureDelay = v),
          unit: " mnt",
        ),
        _sliderField(
          "Keterlambatan Kedatangan",
          arrivalDelay,
          0,
          200,
          (v) => setState(() => arrivalDelay = v),
          unit: " mnt",
        ),
      ],
    );
  }

  // ---------------------------------------------------------------------
  // STEP 3: PENILAIAN LAYANAN
  // ---------------------------------------------------------------------
  Widget _buildRatingStep() {
    return _stepCard(
      title: "Penilaian Layanan",
      children: [
        const Padding(
          padding: EdgeInsets.only(bottom: 12),
          child: Text(
            "Ketuk bintang untuk memberi nilai (1-5)",
            style: TextStyle(fontSize: 12, color: Colors.black45, fontStyle: FontStyle.italic),
          ),
        ),
        ...ratings.keys.map((key) => _starRating(key, ratings[key]!, (v) => setState(() => ratings[key] = v))),
      ],
    );
  }

  // ---------------------------------------------------------------------
  // STEP 4: PILIH MODEL & HASIL
  // ---------------------------------------------------------------------
  Widget _buildResultStep() {
    return _stepCard(
      title: "Pilih Model & Prediksi",
      children: [
        _choiceChips(
          "Arsitektur Deep Learning",
          ["MLP", "LSTM"],
          selectedModel,
          (v) => setState(() => selectedModel = v),
          icons: {"MLP": Icons.hub_rounded, "LSTM": Icons.memory_rounded},
        ),
        const SizedBox(height: 8),
        SizedBox(
          width: double.infinity,
          height: 52,
          child: ElevatedButton(
            onPressed: isLoading ? null : _submitPrediction,
            style: ElevatedButton.styleFrom(
              backgroundColor: const Color(0xFFFF6B6B),
              foregroundColor: Colors.white,
              shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(16)),
              elevation: 0,
            ),
            child: isLoading
                ? const SizedBox(
                    width: 22,
                    height: 22,
                    child: CircularProgressIndicator(color: Colors.white, strokeWidth: 2.5),
                  )
                : const Text("Prediksi Sekarang", style: TextStyle(fontSize: 15, fontWeight: FontWeight.bold)),
          ),
        ),
        const SizedBox(height: 20),
        if (errorMessage != null)
          Container(
            padding: const EdgeInsets.all(16),
            decoration: BoxDecoration(color: const Color(0xFFFFE9E9), borderRadius: BorderRadius.circular(16)),
            child: Row(
              children: [
                const Icon(Icons.error_outline_rounded, color: Color(0xFFE85D5D)),
                const SizedBox(width: 10),
                Expanded(child: Text(errorMessage!, style: const TextStyle(color: Color(0xFFB33939)))),
              ],
            ),
          ),
        if (predictionLabel != null) _buildResultCard(),
      ],
    );
  }

  Widget _buildResultCard() {
    final bool satisfied = predictionLabel!.toLowerCase().contains("satisfied") &&
        !predictionLabel!.toLowerCase().contains("neutral");
    final Color color = satisfied ? const Color(0xFF4ECDC4) : const Color(0xFFFF8B6B);
    final IconData resultIcon = satisfied ? Icons.check_circle_rounded : Icons.sentiment_dissatisfied_rounded;
    final String text = satisfied ? "Penumpang Puas!" : "Penumpang Kurang Puas";

    return Container(
      width: double.infinity,
      padding: const EdgeInsets.all(22),
      decoration: BoxDecoration(
        gradient: LinearGradient(
          colors: [color.withOpacity(0.85), color],
          begin: Alignment.topLeft,
          end: Alignment.bottomRight,
        ),
        borderRadius: BorderRadius.circular(20),
      ),
      child: Column(
        children: [
          Icon(resultIcon, size: 40, color: Colors.white),
          const SizedBox(height: 8),
          Text(text, style: const TextStyle(color: Colors.white, fontSize: 19, fontWeight: FontWeight.bold)),
          const SizedBox(height: 6),
          Text(
            "Model $selectedModel · Probabilitas ${predictionProbability!.toStringAsFixed(1)}%",
            style: const TextStyle(color: Colors.white70, fontSize: 13),
          ),
        ],
      ),
    );
  }

  // ---------------------------------------------------------------------
  // BOTTOM NAVIGATION
  // ---------------------------------------------------------------------
  Widget _buildBottomBar() {
    return Container(
      padding: const EdgeInsets.fromLTRB(20, 12, 20, 16),
      decoration: BoxDecoration(
        color: Colors.white,
        boxShadow: [BoxShadow(color: Colors.black.withOpacity(0.05), blurRadius: 10, offset: const Offset(0, -2))],
      ),
      child: Row(
        children: [
          if (_currentStep > 0)
            Expanded(
              child: OutlinedButton(
                onPressed: _prevStep,
                style: OutlinedButton.styleFrom(
                  padding: const EdgeInsets.symmetric(vertical: 14),
                  side: const BorderSide(color: Color(0xFFDDDDDD)),
                  shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(14)),
                ),
                child: const Text("Kembali", style: TextStyle(color: Colors.black54, fontWeight: FontWeight.w600)),
              ),
            ),
          if (_currentStep > 0) const SizedBox(width: 12),
          if (_currentStep < _totalSteps - 1)
            Expanded(
              flex: 2,
              child: ElevatedButton(
                onPressed: _nextStep,
                style: ElevatedButton.styleFrom(
                  backgroundColor: const Color(0xFF4ECDC4),
                  foregroundColor: Colors.white,
                  padding: const EdgeInsets.symmetric(vertical: 14),
                  shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(14)),
                  elevation: 0,
                ),
                child: Text(
                  stepTitles[_currentStep + 1] == "Hasil" ? "Lanjut ke Hasil" : "Lanjut",
                  style: const TextStyle(fontWeight: FontWeight.bold),
                ),
              ),
            ),
        ],
      ),
    );
  }
}
