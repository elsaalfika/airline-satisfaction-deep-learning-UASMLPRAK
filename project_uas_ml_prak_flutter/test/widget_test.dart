// Basic smoke test untuk Flight Satisfaction AI App.
//
// Test ini memastikan aplikasi bisa dibangun tanpa error dan
// wizard step pertama (Profil) muncul dengan benar.

import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:project_uas_ml_prak_flutter/main.dart';

void main() {
  testWidgets('App builds and shows first step (Profil)', (WidgetTester tester) async {
    // Build aplikasi dan trigger frame pertama.
    await tester.pumpWidget(const FlightSatisfactionApp());

    // Judul header harus tampil.
    expect(find.text('Flight Satisfaction AI'), findsOneWidget);

    // Step pertama ("Profil Penumpang") harus tampil saat pertama kali dibuka.
    expect(find.text('Profil Penumpang'), findsOneWidget);

    // Tombol "Lanjut" harus ada di step pertama.
    expect(find.text('Lanjut'), findsOneWidget);
  });

  testWidgets('Tapping Lanjut moves to Flight step', (WidgetTester tester) async {
    await tester.pumpWidget(const FlightSatisfactionApp());

    // Tap tombol "Lanjut" untuk pindah ke step 2 (Penerbangan).
    await tester.tap(find.text('Lanjut'));
    await tester.pumpAndSettle();

    expect(find.text('Detail Penerbangan'), findsOneWidget);
  });
}