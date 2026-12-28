import SwiftUI

struct CaptureGuideView: View {
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 24) {
                    AlpineCover().frame(height: 190).clipShape(RoundedRectangle(cornerRadius: 22))
                    tip("sun.max", "Choose a still subject", "Soft light and textured surfaces work well. Reflections, moving people and plain walls are difficult to reconstruct.")
                    tip("figure.walk", "Walk in a slow arc", "Keep your subject in the frame. Take small sideways steps so nearby objects move against the background. Turning in place gives little depth.")
                    tip("viewfinder", "Cover the sides", "Keep most of each previous view visible. Go a little higher for a second pass. Stay at one zoom level.")
                    tip("photo.stack", "Using your camera roll", "Choose 8–256 overlapping photos in order, or one continuous clip up to 5 minutes. Start with 20–40 photos or a 10-second clip. Download iCloud originals before going offline.")
                    tip("lock", "Keep your own copy", "Use a memory’s menu to back it up before deleting the app. Choose Import → Restore backup to keep editing on another device. Share a movie if you want to keep the original photos private.")
                }
                .padding(22).frame(maxWidth: 650)
            }
            .background(MemoryStyle.ink)
            .navigationTitle("Capture guide").navigationBarTitleDisplayMode(.inline)
            .toolbar { Button("Done") { dismiss() } }
        }
        .preferredColorScheme(.dark)
        .tint(MemoryStyle.mint)
    }

    private func tip(_ symbol: String, _ title: String, _ text: String) -> some View {
        HStack(alignment: .top, spacing: 14) {
            Image(systemName: symbol).font(.title3).foregroundStyle(MemoryStyle.mint).frame(width: 26)
            VStack(alignment: .leading, spacing: 6) {
                Text(title).font(.headline)
                Text(text).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            }
        }
    }
}

/// Decorative cover for the empty library and capture guide.
struct AlpineCover: View {
    var body: some View {
        Canvas { context, size in
            let width = size.width, height = size.height
            func point(_ x: CGFloat, _ y: CGFloat) -> CGPoint { CGPoint(x: width*x, y: height*y) }
            func color(_ rgb: UInt32) -> Color {
                Color(red: Double(rgb >> 16) / 255, green: Double((rgb >> 8) & 255) / 255, blue: Double(rgb & 255) / 255)
            }
            func gradient(_ top: UInt32, _ bottom: UInt32, from y: CGFloat, to end: CGFloat) {
                context.fill(Path(CGRect(x: 0, y: height*y, width: width, height: height*(end-y))),
                    with: .linearGradient(Gradient(colors: [color(top), color(bottom)]),
                    startPoint: point(0,y), endPoint: point(0,end)))
            }
            func polygon(_ vertices: [(CGFloat, CGFloat)], _ tint: UInt32) {
                var path = Path()
                for (x,y) in vertices {
                    if path.isEmpty { path.move(to: point(x,y)) } else { path.addLine(to: point(x,y)) }
                }
                path.closeSubpath()
                context.fill(path, with: .color(color(tint)))
            }
            gradient(0x77C2BF, 0xFFE1A2, from: 0, to: 0.5)
            let center = point(0.70,0.265)
            let radius = min(width, height) * 0.116
            context.fill(Path(ellipseIn: CGRect(x: center.x-radius, y: center.y-radius,
                                                  width: 2*radius, height: 2*radius)), with: .color(color(0xFFF6CE)))
            polygon([(0,0.36),(0.17,0.29),(0.25,0.32),(0.45,0.19),(0.51,0.28),(0.55,0.26),(0.73,0.40),
                     (0.87,0.27),(1,0.32),(1,0.55),(0,0.55)],0x86AD9F)
            polygon([(0,0.34),(0.18,0.40),(0.34,0.31),(0.47,0.39),(0.62,0.45),(0.83,0.35),
                     (1,0.21),(1,0.58),(0,0.58)],0x508E86)
            polygon([(0.24,0.21),(0.32,0.10),(0.43,0.26),(0.49,0.30),(0.59,0.44),
                     (0.7,0.51),(0,0.51),(0,0.25),(0.09,0.16),(0.19,0.27)],0x2D696C)
            polygon([(0.32,0.10),(0.43,0.26),(0.49,0.30),(0.59,0.44),(0.44,0.34),(0.33,0.23)],0xF4AD77)
            polygon([(0.24,0.21),(0.32,0.10),(0.39,0.20),(0.35,0.175),(0.34,0.19),
                     (0.315,0.15),(0.29,0.21),(0.29,0.17)],0xFFF2D1)
            gradient(0xABD9C4, 0x135964, from: 0.5, to: 1)
            for i in 0..<34 {
                let n = CGFloat(i)
                let x = 0.70 + 0.06 * sin(n*7.2), y = 0.51 + n*0.008
                let w = 0.052 + 0.033 * sin(n*4.13)
                polygon([(x-w,y),(x+w,y),(x+0.015,y+0.004)],0xFBE2A6)
            }
            for side in [false, true] {
                let reach: CGFloat = side ? 0.37 : 0.53
                func x(_ t: CGFloat) -> CGFloat { side ? 1-t : t }
                polygon([(x(0),0.30),(x(reach),0.51),(x(0),0.56)],0x184F50)
                for i in 0...90 {
                    let n = CGFloat(i)
                    let t = n/90
                    let h = (0.04 + 0.08 * abs(sin(n*18.19))) * (1-t)
                    let y = 0.31 + 0.21*t
                    let x0 = x(t*reach)
                    polygon([(x0-0.016,y),(x0,y-h),(x0+0.016,y)],0x184F50)
                }
            }
            polygon([(0.56,0.62),(0.665,0.62),(0.647,0.636),(0.575,0.636)],0x1E4842)
            polygon([(0.61,0.615),(0.61,0.48),(0.561,0.615)],0xFFF3CE)
            polygon([(0.617,0.615),(0.617,0.51),(0.653,0.615)],0xE67C51)
            polygon([(0,0.65),(0.24,0.80),(0.55,0.87),(1,0.63),(1,1),(0,1)],0x103232)
            for i in 0...25 {
                let n = CGFloat(i)
                let x = 0.74+n*0.011
                let h = (0.26 + 0.09 * sin(n*13)) * (0.14 + n/18)
                for tier in 0...3 {
                    let w = h*(0.05+CGFloat(tier)*0.025)
                    let y = 0.85 - h*(0.65-CGFloat(tier)*0.23)
                    polygon([(x-w,y),(x,y-h*0.38),(x+w,y)],0x0A3032)
                }
            }
        }
        .accessibilityHidden(true)
    }
}
