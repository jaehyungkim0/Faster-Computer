// The codes are based on the CKKS-style functional bootstrapping implementation from https://github.com/jaehyungkim0/CRT-FHE

// Use the flag -short to run the examples fast but with insecure parameters.
package main

import (
	"flag"
	"fmt"
	"math"
	"math/cmplx"
	"math/rand"
	"time"
	"math/bits"
	"math/big"

	"github.com/tuneinsight/lattigo/v6/circuits/ckks/polynomial"
	"github.com/tuneinsight/lattigo/v6/circuits/ckks/bootstrapping"
	"github.com/tuneinsight/lattigo/v6/circuits/ckks/dft"
	"github.com/tuneinsight/lattigo/v6/circuits/ckks/mod1"
	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/ring"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
	"github.com/tuneinsight/lattigo/v6/utils/bignum"
)

var flagShort = flag.Bool("short", false, "run the example with a smaller and insecure ring degree.")

func isPrime(n uint64) bool {
	if int(n) <= 1 {
		return false
	}
	if int(n) == 2 || int(n) == 3 {
		return true
	}
	if int(n)%2 == 0 || int(n)%3 == 0 {
		return false
	}
	sqrtN := int(math.Sqrt(float64(n)))
	for i := 5; i <= sqrtN; i += 6 {
		if int(n)%i == 0 || int(n)%(i+2) == 0 {
			return false
		}
	}
	return true
}

// firstKPrimes returns the first k prime numbers in an array
func firstKPrimes(k uint64) []uint64 {
	if k <= 0 {
		return []uint64{}
	}

	primes := []uint64{}
	num := uint64(2) // start from the first prime number

	for len(primes) < int(k) {
		if isPrime(num) {
			primes = append(primes, num)
		}
		num++
	}

	return primes
}

func Moduli(n uint64, k uint64) []uint64 {
	list := firstKPrimes(k)
	result := []uint64{}
	for i:=0; i<int(k); i++ {
		tmp := list[i]
		for tmp * list[i] <= n {
			tmp *= list[i]
		}
		result = append(result, tmp)
	}
	return result
}

// FFT performs the Fast Fourier Transform on an array of complex numbers.
// If invert is true, it performs the inverse FFT.
func FFT(a []complex128, invert bool) {
	n := len(a)
	if n == 1 {
		return
	}
	y0 := make([]complex128, n/2)
	y1 := make([]complex128, n/2)
	for i := 0; i < n/2; i++ {
		y0[i] = a[i*2]
		y1[i] = a[i*2+1]
	}

	FFT(y0, invert)
	FFT(y1, invert)

	angle := 2 * math.Pi / float64(n)
	if invert {
		angle = -angle
	}
	wn := cmplx.Exp(complex(0, angle))
	w := complex(1, 0)

	for i := 0; i < n/2; i++ {
		a[i] = y0[i] + w*y1[i]
		a[i+n/2] = y0[i] - w*y1[i]
		if invert {
			a[i] /= 2
			a[i+n/2] /= 2
		}
		w *= wn
	}
}

// DFT performs a Discrete Fourier Transform, which is suitable for non-power-of-two sizes.
func DFT(a []complex128, invert bool) []complex128 {
	n := len(a)
	out := make([]complex128, n)
	sign := 1.0
	if invert {
		sign = -1.0
	}
	for k := 0; k < n; k++ {
		sum := complex(0, 0)
		for j := 0; j < n; j++ {
			angle := 2 * math.Pi * float64(j*k) / float64(n) * sign
			sum += a[j] * cmplx.Exp(complex(0, angle))
		}
		if invert {
			sum /= complex(float64(n), 0)
		}
		out[k] = sum
	}
	return out
}

// isPowerOfTwo checks if a given integer n is a power of two.
func isPowerOfTwo(n int) bool {
	return (n > 0) && (n&(n-1)) == 0
}

// interpolate constructs the polynomial by evaluating the inverse FFT or DFT as needed.
func interpolate(values []complex128) []complex128 {
	n := len(values)
	if isPowerOfTwo(n) {
		coeffs := make([]complex128, n)
		copy(coeffs, values)
		FFT(coeffs, true) // Perform inverse FFT
		return coeffs
	} else {
		return DFT(values, true) // Use DFT for non-power-of-two sizes
	}
}

// generateRootsOfUnity generates the n-th roots of unity.
func generateRootsOfUnity(n int) []complex128 {
	roots := make([]complex128, n)
	for i := 0; i < n; i++ {
		angle := 2 * math.Pi * float64(i) / float64(n)
		roots[i] = cmplx.Exp(complex(0, angle))
	}
	return roots
}

// constructPolynomial finds the polynomial coefficients such that f(z^i) = i for 0 <= i < n.
func constructPolynomial(n int, deg int) []complex128 {
	// Step 1: Generate n-th roots of unity
	// roots := generateRootsOfUnity(n)

	// Step 2: Set up the values of f at each root
	values := make([]complex128, n)
	for i := 0; i < n; i++ {
		values[i] = complex(float64(i), 0)
	}

	// Step 3: Interpolate to find the coefficients, using DFT or FFT as needed
	coefficients := interpolate(values)
	result := make([]complex128, deg + 1)
	for i := 0; i <= deg; i++ {
		if i >= n {
			result[i] = complex(0,0)
		} else {
			result[i] = coefficients[i]
		}
	}
	return result
}

func cleanPolynomial(n int, deg int) []complex128 {
	coefficients := make([]complex128, deg + 1)
	for i := 0; i <= deg; i++ {
		coefficients[i] = complex(0,0)
	}
	coefficients[1] = complex(1.0 / float64(n) + 1.0, 0)
	coefficients[n+1] = complex(-1.0 / float64(n), 0)
	return coefficients
}


func HermiteInterpolation(n int, deg int) []complex128 {
	z := cmplx.Exp(2 * math.Pi * 1i / complex(float64(n), 0))

	A := make([][]complex128, 2*n)
	b := make([]complex128, 2*n)

	for i := 0; i < n; i++ {
		zi := cmplx.Pow(z, complex(float64(i), 0))

		A[i] = make([]complex128, 2*n)
		for j := 0; j < 2*n; j++ {
			A[i][j] = cmplx.Pow(zi, complex(float64(j), 0))
		}
		b[i] = complex(float64(i), 0)

		A[n+i] = make([]complex128, 2*n)
		for j := 1; j < 2*n; j++ {
			A[n+i][j] = complex(float64(j), 0) * cmplx.Pow(zi, complex(float64(j-1), 0))
		}
		b[n+i] = 0
	}

	list := solveLinearSystem(A, b)
	coeffs := make([]complex128, deg+1)
	for i := 0; i < 2*n; i++ {
		coeffs[i] = list[i]
	}
	for i := 2*n; i <= deg; i++ {
		coeffs[i] = complex(0.0, 0.0)
	}
	return coeffs
}

func solveLinearSystem(A [][]complex128, b []complex128) []complex128 {
	n := len(b)
	for i := 0; i < n; i++ {
		maxRow := i
		for k := i + 1; k < n; k++ {
			if cmplx.Abs(A[k][i]) > cmplx.Abs(A[maxRow][i]) {
				maxRow = k
			}
		}
		A[i], A[maxRow] = A[maxRow], A[i]
		b[i], b[maxRow] = b[maxRow], b[i]

		pivot := A[i][i]
		for j := i; j < n; j++ {
			A[i][j] /= pivot
		}
		b[i] /= pivot

		for k := i + 1; k < n; k++ {
			factor := A[k][i]
			for j := i; j < n; j++ {
				A[k][j] -= factor * A[i][j]
			}
			b[k] -= factor * b[i]
		}
	}

	x := make([]complex128, n)
	for i := n - 1; i >= 0; i-- {
		x[i] = b[i]
		for j := i + 1; j < n; j++ {
			x[i] -= A[i][j] * x[j]
		}
	}

	return x
}


func bitReverse(x, n int) int {
	if n <= 0 {
		return 0
	}
	// Determine number of bits needed to represent n-1
	numBits := bits.Len(uint(n - 1))

	// Reverse the bits of x using the fixed width
	var rev int
	for i := 0; i < numBits; i++ {
		if (x & (1 << i)) != 0 {
			rev |= 1 << (numBits - 1 - i)
		}
	}
	return rev
}

func RootOfUnityPower(m int, t int) complex128 {
	if m <= 0 {
		panic("m must be a positive integer")
	}
	angle := 2 * math.Pi * float64(t) / float64(m)
	return cmplx.Rect(1, angle) // modulus 1, angle 2πt/m
}

func main() {

	flag.Parse()

	// Default LogN, which with the following defined parameters
	// provides a security of 128-bit.
	LogN := 16

	if *flagShort {
		LogN -= 4
	}

	//============================
	//=== 1) SCHEME PARAMETERS ===
	//============================

	// In this example, for a pratical purpose, the residual parameters and bootstrapping
	// parameters are the same. But in practice the residual parameters would not contain the
	// moduli for the CoeffsToSlots and EvalMod steps.
	// With LogN=16, LogQP=1221 and H=192, these parameters achieve well over 128-bit of security.
	// For the purpose of the example, only one prime is allocated to the circuit in the slots domain
	// and no prime is allocated to the circuit in the coeffs domain.

	LogDefaultScale := 53

	q0 := []int{53}                                    // 3) ScaleDown & 4) ModUp
	qiSlotsToCoeffs := []int{53, 53, 53, 53, 53}               // 1) SlotsToCoeffs
	qiCircuitSlots := []int{53, 53, 53, 53, 53, 53}
	qiEvalMod := []int{53, 53, 53, 53, 53, 53, 53, 53}
	qiCoeffsToSlots := []int{53, 53, 53}           // 5) CoeffsToSlots

	LogQ := append(q0, qiSlotsToCoeffs...)
	LogQ = append(LogQ, qiCircuitSlots...)
	LogQ = append(LogQ, qiEvalMod...)
	LogQ = append(LogQ, qiCoeffsToSlots...)

	params, err := ckks.NewParametersFromLiteral(ckks.ParametersLiteral{
		LogN:            LogN,                      // Log2 of the ring degree
		LogQ:            LogQ,                      // Log2 of the ciphertext modulus
		LogP:            []int{53, 53, 53, 53, 53, 53}, // Log2 of the key-switch auxiliary prime moduli
		LogDefaultScale: LogDefaultScale,           // Log2 of the scale
		Xs:              ring.Ternary{H: 192},
	})

	if err != nil {
		panic(err)
	}

	//====================================
	//=== 2) BOOTSTRAPPING PARAMETERS ===
	//====================================

	// CoeffsToSlots parameters (homomorphic encoding)
	CoeffsToSlotsParameters := dft.MatrixLiteral{
		Type:         dft.HomomorphicEncode,
		Format:       dft.RepackImagAsReal, // Returns the real and imaginary part into separate ciphertexts
		LogSlots:     params.LogMaxSlots(),
		LevelQ:       params.MaxLevelQ(),
		LevelP:       params.MaxLevelP(),
		LogBSGSRatio: 1,
		Levels:       []int{1, 1, 1}, //qiCoeffsToSlots
	}

	// Parameters of the homomorphic modular reduction x mod 1
	Mod1ParametersLiteral := mod1.ParametersLiteral{
		LevelQ:          params.MaxLevel() - CoeffsToSlotsParameters.Depth(true),
		LogScale:        53,               // Matches qiEvalMod
		Mod1Type:        mod1.CosDiscrete, // Multi-interval Chebyshev interpolation
		Mod1Degree:      30,               // Depth 5
		DoubleAngle:     3,                // Depth 3
		K:               16,               // With EphemeralSecretWeight = 32 and 2^{15} slots, ensures < 2^{-138.7} failure probability
		LogMessageRatio: 0,               // q/|m| = 1
		Mod1InvDegree:   0,                // Depth 0
	}

	// SlotsToCoeffs parameters (homomorphic decoding)
	SlotsToCoeffsParameters := dft.MatrixLiteral{
		Type:         dft.HomomorphicDecode,
		LogSlots:     params.LogMaxSlots(),
		LogBSGSRatio: 1,
		LevelP:       params.MaxLevelP(),
		Levels:       []int{1, 1, 1}, // qiSlotsToCoeffs
	}

	SlotsToCoeffsParameters.LevelQ = len(SlotsToCoeffsParameters.Levels) + 2 // for radix multiplication

	// Custom bootstrapping.Parameters.
	// All fields are public and can be manually instantiated.
	btpParams := bootstrapping.Parameters{
		ResidualParameters:      params,
		BootstrappingParameters: params,
		SlotsToCoeffsParameters: SlotsToCoeffsParameters,
		Mod1ParametersLiteral:   Mod1ParametersLiteral,
		CoeffsToSlotsParameters: CoeffsToSlotsParameters,
		EphemeralSecretWeight:   32, // > 128bit secure for LogN=16 and LogQP = 115.
		CircuitOrder:            bootstrapping.DecodeThenModUp,
	}

	// We pring some information about the bootstrapping parameters (which are identical to the residual parameters in this example).
	// We can notably check that the LogQP of the bootstrapping parameters is smaller than 1550, which ensures
	// 128-bit of security as explained above.
	fmt.Printf("Bootstrapping parameters: logN=%d, logSlots=%d, H(%d; %d), sigma=%f, logQP=%f, levels=%d, scale=2^%d\n",
		btpParams.BootstrappingParameters.LogN(),
		btpParams.BootstrappingParameters.LogMaxSlots(),
		btpParams.BootstrappingParameters.XsHammingWeight(),
		btpParams.EphemeralSecretWeight,
		btpParams.BootstrappingParameters.Xe(),
		btpParams.BootstrappingParameters.LogQP(),
		btpParams.BootstrappingParameters.QCount(),
		btpParams.BootstrappingParameters.LogDefaultScale())

	//===========================
	//=== 3) KEYGEN & ENCRYPT ===
	//===========================

	// Now that both the residual and bootstrapping parameters are instantiated, we can
	// instantiate the usual necessary object to encode, encrypt and decrypt.

	// Scheme context and keys
	kgen := rlwe.NewKeyGenerator(params)

	sk, pk := kgen.GenKeyPairNew()

	encoder := ckks.NewEncoder(params)
	decryptor := rlwe.NewDecryptor(params, sk)
	encryptor := rlwe.NewEncryptor(params, pk)

	fmt.Println()
	fmt.Println("Generating bootstrapping evaluation keys...")
	evk, _, err := btpParams.GenEvaluationKeys(sk)
	if err != nil {
		panic(err)
	}
	fmt.Println("Done")

	//========================
	//=== 4) BOOTSTRAPPING ===
	//========================

	// Instantiates the bootstrapper
	var eval *bootstrapping.Evaluator
	if eval, err = bootstrapping.NewEvaluator(btpParams, evk); err != nil {
		panic(err)
	}

	// Define Computer Parameters
	// l = log2(b), m = 2k.
	l := 4
	m := 1024

	// Define Modulo Parameters
	mods := uint64(1 << l)
	deg_eval := 2*(1 << l)-1
	sum := math.Log2(float64(mods))
	fmt.Printf("The modulus size in bits: %f\n", float64(sum))

	total_max_err := 0.0
	total_mean_err := 0.0
	num_iter := 20
	var totalDuration time.Duration

	for iter := 0; iter < num_iter; iter++ {
	fmt.Println()
	fmt.Printf("Iteration %d starts...\n", iter)

	pt1 := ckks.NewPlaintext(params, SlotsToCoeffsParameters.LevelQ + 2)
	pt2 := ckks.NewPlaintext(params, SlotsToCoeffsParameters.LevelQ + 2)
	ptConst1 := ckks.NewPlaintext(params, SlotsToCoeffsParameters.LevelQ + 2)
	ptConst2 := ckks.NewPlaintext(params, SlotsToCoeffsParameters.LevelQ + 2)
	ptConst3 := ckks.NewPlaintext(params, SlotsToCoeffsParameters.LevelQ + 2)
	ptConst4 := ckks.NewPlaintext(params, SlotsToCoeffsParameters.LevelQ + 2)
	ptConst5 := ckks.NewPlaintext(params, SlotsToCoeffsParameters.LevelQ + 2)
	ptInv1 := ckks.NewPlaintext(params, SlotsToCoeffsParameters.LevelQ + 2)
	ptInv2 := ckks.NewPlaintext(params, SlotsToCoeffsParameters.LevelQ + 2)
	ptInv3 := ckks.NewPlaintext(params, SlotsToCoeffsParameters.LevelQ + 2)
	ptInv4 := ckks.NewPlaintext(params, SlotsToCoeffsParameters.LevelQ + 2)
	ptMask1 := ckks.NewPlaintext(params, SlotsToCoeffsParameters.LevelQ + 2)
	ptMask2 := ckks.NewPlaintext(params, SlotsToCoeffsParameters.LevelQ + 2)
	ptMask3 := ckks.NewPlaintext(params, SlotsToCoeffsParameters.LevelQ + 2)
	ptMask4 := ckks.NewPlaintext(params, SlotsToCoeffsParameters.LevelQ + 2)
	ptMask5 := ckks.NewPlaintext(params, SlotsToCoeffsParameters.LevelQ + 2)

	large1 := make([]uint64, 2*params.MaxSlots())
	large2 := make([]uint64, 2*params.MaxSlots())
	largeWant := make([]uint64, 2*params.MaxSlots())
	largeConst1 := make([]int64, 2*params.MaxSlots())
	largeConst2 := make([]int64, 2*params.MaxSlots())
	largeConst3 := make([]int64, 2*params.MaxSlots())
	largeConst4 := make([]int64, 2*params.MaxSlots())
	largeConst5 := make([]int64, 2*params.MaxSlots())
	largeInv1 := make([]int64, 2*params.MaxSlots())
	largeInv2 := make([]int64, 2*params.MaxSlots())
	largeInv3 := make([]int64, 2*params.MaxSlots())
	largeInv4 := make([]int64, 2*params.MaxSlots())
	combineWant := make([]*big.Int, 2*params.MaxSlots()/m)
	combine1 := make([]*big.Int, 2*params.MaxSlots()/m)
	combine2 := make([]*big.Int, 2*params.MaxSlots()/m)
	combineTest := make([]*big.Int, 2*params.MaxSlots()/m)

	rand.Seed(time.Now().UnixNano())
	
	for i := range large1 {
	if ((i % m) >= m/2) {
	large1[i] = uint64(0)
	large2[i] = uint64(0)
	} else {
	large1[i] = rand.Uint64() % ((uint64(1) << l) * 6)
	large2[i] = rand.Uint64() % ((uint64(1) << l) * 6)
	}
	if ((i % m) == 1) {
	largeConst1[i] = int64(1)
	} else {
	largeConst1[i] = int64(0)
	}
	if ((i % m) == 2) {
	largeConst2[i] = int64(1)
	} else {
	largeConst2[i] = int64(0)
	}
	if ((i % m) == 3) {
	largeConst3[i] = int64(1)
	} else {
	largeConst3[i] = int64(0)
	}
	if ((i % m) == 4) {
	largeConst4[i] = int64(1)
	} else {
	largeConst4[i] = int64(0)
	}
	if ((i % m) == 5) {
	largeConst5[i] = int64(1)
	} else {
	largeConst5[i] = int64(0)
	}
	if ((i % m) == m-1) {
	largeInv1[i] = int64(-1)
	} else {
	largeInv1[i] = int64(0)
	}
	if ((i % m) == m-2) {
	largeInv2[i] = int64(-1)
	} else {
	largeInv2[i] = int64(0)
	}
	if ((i % m) == m-3) {
	largeInv3[i] = int64(-1)
	} else {
	largeInv3[i] = int64(0)
	}
	if ((i % m) == m-4) {
	largeInv4[i] = int64(-1)
	} else {
	largeInv4[i] = int64(0)
	}
	}

	for i := range large1 {
	pos := i / m
	idx := i % m
	largeWant[i] = uint64(0)
	for j := 0; j <= idx; j++ {
	largeWant[i] += large1[m * pos + j] * large2[m * pos + idx - j]
	}
	}

	two := big.NewInt(2)
	modbig := new(big.Int).Exp(two, big.NewInt(int64(l * m / 2)), nil)

	for i := range combineWant {
	combine1[i] = big.NewInt(0)
	combine2[i] = big.NewInt(0)
	for j := 0; j < m/2; j++ {
	tmp := big.NewInt(int64(large1[i * m + j]))
	shift := new(big.Int).Exp(two, big.NewInt(int64(l * j)), nil)
	tmp = new(big.Int).Mul(tmp, shift)
	combine1[i] = new(big.Int).Add(combine1[i], tmp)
	tmp = big.NewInt(int64(large2[i * m + j]))
	tmp = new(big.Int).Mul(tmp, shift)
	combine2[i] = new(big.Int).Add(combine2[i], tmp)
	}
	combineWant[i] = new(big.Int).Mul(combine1[i], combine2[i])
	combineWant[i] = new(big.Int).Mod(combineWant[i], modbig) 
	}
	
	vec1 := make([]complex128, params.MaxSlots())
	vec2 := make([]complex128, params.MaxSlots())
	vecWant := make([]complex128, params.MaxSlots())

	vecConst1 := make([]complex128, params.MaxSlots())
	vecConst2 := make([]complex128, params.MaxSlots())
	vecConst3 := make([]complex128, params.MaxSlots())
	vecConst4 := make([]complex128, params.MaxSlots())
	vecConst5 := make([]complex128, params.MaxSlots())
	vecInv1 := make([]complex128, params.MaxSlots())
	vecInv2 := make([]complex128, params.MaxSlots())
	vecInv3 := make([]complex128, params.MaxSlots())
	vecInv4 := make([]complex128, params.MaxSlots())
	vecMask1 := make([]complex128, params.MaxSlots())
	vecMask2 := make([]complex128, params.MaxSlots())
	vecMask3 := make([]complex128, params.MaxSlots())
	vecMask4 := make([]complex128, params.MaxSlots())
	vecMask5 := make([]complex128, params.MaxSlots())

	for i := range vec1 {
	pos := i / (m/2)
	idx := bitReverse(i % (m/2), m/2)
	vec1[i] = complex(float64(large1[m * pos + idx]), float64(large1[m * pos + idx + m/2]))
	vec2[i] = complex(float64(large2[m * pos + idx]), float64(large2[m * pos + idx + m/2]))
	vecWant[i] = complex(float64(largeWant[m * pos + idx]), float64(largeWant[m * pos + idx + m/2]))
	vecConst1[i] = complex(float64(largeConst1[m * pos + idx]), float64(largeConst1[m * pos + idx + m/2])) / complex(float64(mods * mods), 0)
	vecConst2[i] = complex(float64(largeConst2[m * pos + idx]), float64(largeConst2[m * pos + idx + m/2])) / complex(float64(mods * mods * mods), 0)
	vecConst3[i] = complex(float64(largeConst3[m * pos + idx]), float64(largeConst3[m * pos + idx + m/2])) / complex(float64(mods * mods * mods * mods), 0)
	vecConst4[i] = complex(float64(largeConst4[m * pos + idx]), float64(largeConst4[m * pos + idx + m/2])) / complex(float64(mods * mods * mods * mods * mods), 0)
	vecConst5[i] = complex(float64(largeConst5[m * pos + idx]), float64(largeConst5[m * pos + idx + m/2])) / complex(float64(mods * mods * mods * mods * mods * mods), 0)
	vecInv1[i] = complex(float64(largeInv1[m * pos + idx]), float64(largeInv1[m * pos + idx + m/2]))
	vecInv2[i] = complex(float64(largeInv2[m * pos + idx]), float64(largeInv2[m * pos + idx + m/2]))
	vecInv3[i] = complex(float64(largeInv3[m * pos + idx]), float64(largeInv3[m * pos + idx + m/2]))
	vecInv4[i] = complex(float64(largeInv4[m * pos + idx]), float64(largeInv4[m * pos + idx + m/2]))
	if (idx == 0) {
	vecMask1[i] = complex(0, 0)
	} else {
	vecMask1[i] = complex(float64(1), 0)
	}
	if (idx == 0 || idx == 1) {
	vecMask2[i] = complex(0, 0)
	} else {
	vecMask2[i] = complex(float64(1), 0)
	}
	if (idx == 0 || idx == 1 || idx == 2) {
	vecMask3[i] = complex(0, 0)
	} else {
	vecMask3[i] = complex(float64(1), 0)
	}
	if (idx == 0 || idx == 1 || idx == 2 || idx == 3) {
	vecMask4[i] = complex(0, 0)
	} else {
	vecMask4[i] = complex(float64(1), 0)
	}
	if (idx == 0 || idx == 1 || idx == 2 || idx == 3 || idx == 4) {
	vecMask5[i] = complex(0, 0)
	} else {
	vecMask5[i] = complex(float64(1), 0)
	}
	}

	var ct1 *rlwe.Ciphertext
	var ct2 *rlwe.Ciphertext
	var ct *rlwe.Ciphertext
	var ctConst1 *rlwe.Ciphertext
	var ctConst2 *rlwe.Ciphertext
	var ctConst3 *rlwe.Ciphertext
	var ctConst4 *rlwe.Ciphertext
	var ctConst5 *rlwe.Ciphertext
	var ctInv1 *rlwe.Ciphertext
	var ctInv2 *rlwe.Ciphertext
	var ctInv3 *rlwe.Ciphertext
	var ctInv4 *rlwe.Ciphertext
	
	err = encoder.Encode(vec1, pt1)
	err = encoder.Encode(vec2, pt2)
	err = encoder.Encode(vecConst1, ptConst1)
	err = encoder.Encode(vecConst2, ptConst2)
	err = encoder.Encode(vecConst3, ptConst3)
	err = encoder.Encode(vecConst4, ptConst4)
	err = encoder.Encode(vecConst5, ptConst5)
	err = encoder.Encode(vecMask1, ptMask1)
	err = encoder.Encode(vecMask2, ptMask2)
	err = encoder.Encode(vecMask3, ptMask3)
	err = encoder.Encode(vecMask4, ptMask4)
	err = encoder.Encode(vecMask5, ptMask5)
	err = encoder.Encode(vecInv1, ptInv1)
	err = encoder.Encode(vecInv2, ptInv2)
	err = encoder.Encode(vecInv3, ptInv3)
	err = encoder.Encode(vecInv4, ptInv4)

	ct1, err = encryptor.EncryptNew(pt1)
	ct2, err = encryptor.EncryptNew(pt2)
	ctConst1, err = encryptor.EncryptNew(ptConst1)
	ctConst2, err = encryptor.EncryptNew(ptConst2)
	ctConst3, err = encryptor.EncryptNew(ptConst3)
	ctConst4, err = encryptor.EncryptNew(ptConst4)
	ctConst5, err = encryptor.EncryptNew(ptConst5)
	ctInv1, err = encryptor.EncryptNew(ptInv1)
	ctInv2, err = encryptor.EncryptNew(ptInv2)
	ctInv3, err = encryptor.EncryptNew(ptInv3)
	ctInv4, err = encryptor.EncryptNew(ptInv4)

	var ciphertext *rlwe.Ciphertext

	// Define mapping
	pos := make([][]int, 1)
	for i:=0; i < 1; i++ {
		pos[i] = make([]int, ct1.Slots())
		for j:=0; j < ct1.Slots(); j++ {
			pos[i][j] = (ct1.Slots()) * i + j
		}
	}

	mapping := make(map[int][]int)
	for i:=0; i < 1; i++ {
		mapping[i] = pos[i]
	}

	boot_count := 0
	
	Bootstrap := func() {
	boot_count += 1

	// Step 2: scale to q/|m|
	if ciphertext, _, err = eval.ScaleDown(ciphertext); err != nil {
		panic(err)
	}

	// Step 3 : Extend the basis from q to Q
	if ciphertext, err = eval.ModUp(ciphertext); err != nil {
		panic(err)
	}

	// Step 4 : CoeffsToSlots (Homomorphic encoding)
	// Note: expects the result to be given in bit-reversed order
	// Also, we need the homomorphic encoding to split the real and
	// imaginary parts into two pure real ciphertexts, because the
	// homomorphic modular reduction is only defined on the reals.
	// The `imag` ciphertext can be ignored if the original input
	// is purely real.
	var real, imag *rlwe.Ciphertext
	if real, imag, err = eval.CoeffsToSlots(ciphertext); err != nil {
		panic(err)
	}

	// Step 5 : EvalMod (Homomorphic modular reduction)
	if imag, err = eval.EvalModAndScale(real, 2 * math.Pi); err != nil {
		panic(err)
	}

	if real, err = eval.EvalElseAndScale(real, 2 * math.Pi); err != nil {
		panic(err)
	}

	// Recombines the real and imaginary part
	if err = eval.Evaluator.Mul(imag, 1i, imag); err != nil {
		panic(err)
	}

	if err = eval.Evaluator.Add(real, imag, ciphertext); err != nil {
		panic(err)
	}

	// Evaluator
	opeval := ckks.NewEvaluator(params, evk)
	// Instantiates the polynomial evaluator
	polyEval := polynomial.NewEvaluator(params, opeval)

	// Step 6 : Polynomial Evaluation
	var polys polynomial.PolynomialVector
	eval_poly_vec := make([]bignum.Polynomial, 1)
	for i:=0; i < 1; i++ {
		eval_poly_vec[i] = bignum.NewPolynomial(0, HermiteInterpolation(int(mods), deg_eval), nil)
	}
        if polys, err = polynomial.NewPolynomialVector(eval_poly_vec, mapping); err != nil {
                panic(err)
        }
	if ciphertext, err = polyEval.Evaluate(ciphertext, polys, params.DefaultScale()); err != nil {
		panic(err)
	}
	}

	// Setting constants
	if ctConst1, err = eval.SlotsToCoeffsPart(ctConst1, 0); err != nil {
		panic(err)
	}
	if ctConst1, err = eval.SlotsToCoeffsPart(ctConst1, 1); err != nil {
		panic(err)
	}
	ptConst1 = decryptor.DecryptNew(ctConst1)
	if ctConst2, err = eval.SlotsToCoeffsPart(ctConst2, 0); err != nil {
		panic(err)
	}
	if ctConst2, err = eval.SlotsToCoeffsPart(ctConst2, 1); err != nil {
		panic(err)
	}
	ptConst2 = decryptor.DecryptNew(ctConst2)
	if ctConst3, err = eval.SlotsToCoeffsPart(ctConst3, 0); err != nil {
		panic(err)
	}
	if ctConst3, err = eval.SlotsToCoeffsPart(ctConst3, 1); err != nil {
		panic(err)
	}
	ptConst3 = decryptor.DecryptNew(ctConst3)
	if ctConst4, err = eval.SlotsToCoeffsPart(ctConst4, 0); err != nil {
		panic(err)
	}
	if ctConst4, err = eval.SlotsToCoeffsPart(ctConst4, 1); err != nil {
		panic(err)
	}
	ptConst4 = decryptor.DecryptNew(ctConst4)
	if ctConst5, err = eval.SlotsToCoeffsPart(ctConst5, 0); err != nil {
		panic(err)
	}
	if ctConst5, err = eval.SlotsToCoeffsPart(ctConst5, 1); err != nil {
		panic(err)
	}
	ptConst5 = decryptor.DecryptNew(ctConst5)
	if ctInv1, err = eval.SlotsToCoeffsPart(ctInv1, 0); err != nil {
		panic(err)
	}
	if ctInv1, err = eval.SlotsToCoeffsPart(ctInv1, 1); err != nil {
		panic(err)
	}
	ptInv1 = decryptor.DecryptNew(ctInv1)
	if ctInv2, err = eval.SlotsToCoeffsPart(ctInv2, 0); err != nil {
		panic(err)
	}
	if ctInv2, err = eval.SlotsToCoeffsPart(ctInv2, 1); err != nil {
		panic(err)
	}
	ptInv2 = decryptor.DecryptNew(ctInv2)
	if ctInv3, err = eval.SlotsToCoeffsPart(ctInv3, 0); err != nil {
		panic(err)
	}
	if ctInv3, err = eval.SlotsToCoeffsPart(ctInv3, 1); err != nil {
		panic(err)
	}
	ptInv3 = decryptor.DecryptNew(ctInv3)
	if ctInv4, err = eval.SlotsToCoeffsPart(ctInv4, 0); err != nil {
		panic(err)
	}
	if ctInv4, err = eval.SlotsToCoeffsPart(ctInv4, 1); err != nil {
		panic(err)
	}
	ptInv4 = decryptor.DecryptNew(ctInv4)

	// Timer starts
	start := time.Now()
	ciphertext = ct1.CopyNew()
	ct = ct2.CopyNew()

	
	if ciphertext, err = eval.SlotsToCoeffsPart(ciphertext, 0); err != nil {
		panic(err)
	}
	if ciphertext, err = eval.SlotsToCoeffsPart(ciphertext, 1); err != nil {
		panic(err)
	}
	if ct, err = eval.SlotsToCoeffsPart(ct, 0); err != nil {
		panic(err)
	}
	if ct, err = eval.SlotsToCoeffsPart(ct, 1); err != nil {
		panic(err)
	}

	if err = eval.Evaluator.MulRelin(ciphertext, ct, ciphertext); err != nil {
		panic(err)
	}
	if err = eval.Rescale(ciphertext, ciphertext); err != nil {
		panic(err)
	}

	ct = ciphertext.CopyNew() // Save the original ciphertext

	if err = eval.Evaluator.Mul(ciphertext, 1.0 / float64(mods), ciphertext); err != nil {
		panic(err)
	}
	if err = eval.Rescale(ciphertext, ciphertext); err != nil {
		panic(err)
	}

	var tct0 *rlwe.Ciphertext
	var tct1 *rlwe.Ciphertext
	var tct2 *rlwe.Ciphertext
	var tct3 *rlwe.Ciphertext
	var tct4 *rlwe.Ciphertext
	var tct5 *rlwe.Ciphertext

	// Intermediate Bootstrapping
	if ciphertext, err = eval.SlotsToCoeffsPart(ciphertext, 2); err != nil {
		panic(err)
	}
	Bootstrap()
	tct0 = ciphertext.CopyNew()
	if ciphertext, err = eval.SlotsToCoeffsPart(ciphertext, 0); err != nil {
		panic(err)
	}
	if ciphertext, err = eval.SlotsToCoeffsPart(ciphertext, 1); err != nil {
		panic(err)
	}

	if err = eval.Evaluator.Sub(ct, ciphertext, ct); err != nil {
		panic(err)
	}
	if err = eval.Evaluator.Mul(ct, ptConst1, ciphertext); err != nil {
		panic(err)
	}
	if err = eval.Rescale(ciphertext, ciphertext); err != nil {
		panic(err)
	}
	
	// Intermediate Bootstrapping
	if ciphertext, err = eval.SlotsToCoeffsPart(ciphertext, 2); err != nil {
		panic(err)
	}
	Bootstrap()
	tct1 = ciphertext.CopyNew()
	if err = eval.Evaluator.Mul(tct1, ptMask1, tct1); err != nil {
		panic(err)
	}
	if err = eval.Rescale(tct1, tct1); err != nil {
		panic(err)
	}

	if ciphertext, err = eval.SlotsToCoeffsPart(ciphertext, 0); err != nil {
		panic(err)
	}
	if ciphertext, err = eval.SlotsToCoeffsPart(ciphertext, 1); err != nil {
		panic(err)
	}
	if err = eval.Evaluator.Mul(ciphertext, ptInv1, ciphertext); err != nil {
		panic(err)
	}
	if err = eval.Rescale(ciphertext, ciphertext); err != nil {
		panic(err)
	}

	if err = eval.Evaluator.Mul(ciphertext, mods, ciphertext); err != nil {
		panic(err)
	}	
	if err = eval.Evaluator.Sub(ct, ciphertext, ct); err != nil {
		panic(err)
	}
	if err = eval.Evaluator.Mul(ct, ptConst2, ciphertext); err != nil {
		panic(err)
	}
	if err = eval.Rescale(ciphertext, ciphertext); err != nil {
		panic(err)
	}

	// Intermediate Bootstrapping
	if ciphertext, err = eval.SlotsToCoeffsPart(ciphertext, 2); err != nil {
		panic(err)
	}
	Bootstrap()
	tct2 = ciphertext.CopyNew()
	if err = eval.Evaluator.Mul(tct2, ptMask2, tct2); err != nil {
		panic(err)
	}
	if err = eval.Rescale(tct2, tct2); err != nil {
		panic(err)
	}
	if ciphertext, err = eval.SlotsToCoeffsPart(ciphertext, 0); err != nil {
		panic(err)
	}
	if ciphertext, err = eval.SlotsToCoeffsPart(ciphertext, 1); err != nil {
		panic(err)
	}
	if err = eval.Evaluator.Mul(ciphertext, ptInv2, ciphertext); err != nil {
		panic(err)
	}
	if err = eval.Rescale(ciphertext, ciphertext); err != nil {
		panic(err)
	}

	if err = eval.Evaluator.Mul(ciphertext, mods * mods, ciphertext); err != nil {
		panic(err)
	}	
	if err = eval.Evaluator.Sub(ct, ciphertext, ct); err != nil {
		panic(err)
	}
	if err = eval.Evaluator.Mul(ct, ptConst3, ciphertext); err != nil {
		panic(err)
	}
	if err = eval.Rescale(ciphertext, ciphertext); err != nil {
		panic(err)
	}

	// Intermediate Bootstrapping
	if ciphertext, err = eval.SlotsToCoeffsPart(ciphertext, 2); err != nil {
		panic(err)
	}
	Bootstrap()
	tct3 = ciphertext.CopyNew()
	if err = eval.Evaluator.Mul(tct3, ptMask3, tct3); err != nil {
		panic(err)
	}
	if err = eval.Rescale(tct3, tct3); err != nil {
		panic(err)
	}
	
	if ciphertext, err = eval.SlotsToCoeffsPart(ciphertext, 0); err != nil {
		panic(err)
	}
	if ciphertext, err = eval.SlotsToCoeffsPart(ciphertext, 1); err != nil {
		panic(err)
	}
	if err = eval.Evaluator.Mul(ciphertext, ptInv3, ciphertext); err != nil {
		panic(err)
	}
	if err = eval.Rescale(ciphertext, ciphertext); err != nil {
		panic(err)
	}

	if err = eval.Evaluator.Mul(ciphertext, mods * mods * mods, ciphertext); err != nil {
		panic(err)
	}	
	if err = eval.Evaluator.Sub(ct, ciphertext, ct); err != nil {
		panic(err)
	}
	if err = eval.Evaluator.Mul(ct, ptConst4, ciphertext); err != nil {
		panic(err)
	}
	if err = eval.Rescale(ciphertext, ciphertext); err != nil {
		panic(err)
	}

	// Intermediate Bootstrapping
	if ciphertext, err = eval.SlotsToCoeffsPart(ciphertext, 2); err != nil {
		panic(err)
	}
	Bootstrap()
	tct4 = ciphertext.CopyNew()
	if err = eval.Evaluator.Mul(tct4, ptMask4, tct4); err != nil {
		panic(err)
	}
	if err = eval.Rescale(tct4, tct4); err != nil {
		panic(err)
	}

	if ciphertext, err = eval.SlotsToCoeffsPart(ciphertext, 0); err != nil {
		panic(err)
	}
	if ciphertext, err = eval.SlotsToCoeffsPart(ciphertext, 1); err != nil {
		panic(err)
	}
	if err = eval.Evaluator.Mul(ciphertext, ptInv4, ciphertext); err != nil {
		panic(err)
	}
	if err = eval.Rescale(ciphertext, ciphertext); err != nil {
		panic(err)
	}

	if err = eval.Evaluator.Mul(ciphertext, mods * mods * mods * mods, ciphertext); err != nil {
		panic(err)
	}	
	if err = eval.Evaluator.Sub(ct, ciphertext, ct); err != nil {
		panic(err)
	}
	if err = eval.Evaluator.Mul(ct, ptConst5, ciphertext); err != nil {
		panic(err)
	}
	if err = eval.Rescale(ciphertext, ciphertext); err != nil {
		panic(err)
	}

	// Intermediate Bootstrapping
	if ciphertext, err = eval.SlotsToCoeffsPart(ciphertext, 2); err != nil {
		panic(err)
	}
	Bootstrap()
	tct5 = ciphertext.CopyNew()
	if err = eval.Evaluator.Mul(tct5, ptMask5, tct5); err != nil {
		panic(err)
	}
	if err = eval.Rescale(tct5, tct5); err != nil {
		panic(err)
	}

	// Summation at the end
	if err = eval.Evaluator.Add(tct0, tct1, ct); err != nil {
		panic(err)
	}
	if err = eval.Evaluator.Add(ct, tct2, ct); err != nil {
		panic(err)
	}
	if err = eval.Evaluator.Add(ct, tct3, ct); err != nil {
		panic(err)
	}
	if err = eval.Evaluator.Add(ct, tct4, ct); err != nil {
		panic(err)
	}
	if err = eval.Evaluator.Add(ct, tct5, ct); err != nil {
		panic(err)
	}

	elapsed := time.Since(start)
	totalDuration += elapsed
	fmt.Printf("Multiplication time: %s\n", elapsed)
	fmt.Println("Number of bootstrapping used: ", boot_count)

	//==================
	//=== 5) DECRYPT ===
	//==================

	// Decrypt, print and compare with the plaintext values
	vecTest := printDebug(params, ct, vecWant, decryptor, encoder)
	
	max_err := 0.0
	mean_err := 0.0
	// Decrypt, print and compare with the plaintext values
	for j := 0; j < params.MaxSlots(); j++ {
		tmp := vecTest[j]
		this_err_real := math.Abs(real(tmp) - math.Round(real(tmp)))
		this_err_imag := math.Abs(imag(tmp) - math.Round(imag(tmp)))
		mean_err += this_err_real
		mean_err += this_err_imag
		max_err = math.Max(max_err, this_err_real)
		max_err = math.Max(max_err, this_err_imag)
	}
	mean_err /= float64(2 * params.MaxSlots())
	fmt.Println("Max Error in Log 2: ", math.Log2(max_err))
	fmt.Println("Mean Error in Log 2: ", math.Log2(mean_err))
	total_max_err = math.Max(max_err, total_max_err)
	total_mean_err += mean_err
	
	largeTest := make([]uint64, 2*params.MaxSlots())
	
	for i := range largeTest {
	pos := i / m
	idx := bitReverse(i % (m/2), m/2)
	if ((i % m) < m/2) {
	largeTest[i] = uint64(math.Round(real(vecTest[(m/2) * pos + idx])))
	} else {
	largeTest[i] = uint64(math.Round(imag(vecTest[(m/2) * pos + idx])))
	}
	}

	for i := range combineTest {
	combineTest[i] = big.NewInt(0)
	for j := 0; j < m/2; j++ {
	tmp := big.NewInt(int64(largeTest[i * m + j]))
	shift := new(big.Int).Exp(two, big.NewInt(int64(l * j)), nil)
	tmp = new(big.Int).Mul(tmp, shift)
	combineTest[i] = new(big.Int).Add(combineTest[i], tmp)
	}
	combineTest[i] = new(big.Int).Mod(combineTest[i], modbig)
	}
	working := 1
	for i := range combineTest {
	if (combineWant[i].Cmp(combineTest[i]) != 0) {
		working = 0
	}
	}
	if (working == 1) {
	fmt.Println("Correctness checked!")
	} else {
	fmt.Println("Correctness failed.")
	}

	fmt.Println("CombineTest: ", combineTest[0], combineTest[1], combineTest[2], combineTest[3])
	fmt.Println("CombineWant: ", combineWant[0], combineWant[1], combineWant[2], combineWant[3])
}
	total_mean_err /= float64(num_iter)
	fmt.Println("-----------------------------------")
	fmt.Println()
	fmt.Println("Total Max Error in Log 2", math.Log2(total_max_err))
	fmt.Println("Total Mean Error in Log 2", math.Log2(total_mean_err))
	fmt.Println("Average Execution Time: ", totalDuration / time.Duration(num_iter))
}

func printDebug(params ckks.Parameters, ciphertext *rlwe.Ciphertext, valuesWant []complex128, decryptor *rlwe.Decryptor, encoder *ckks.Encoder) (valuesTest []complex128) {

	slots := ciphertext.Slots()

	if !ciphertext.IsBatched {
		slots *= 2
	}

	valuesTest = make([]complex128, slots)

	if err := encoder.Decode(decryptor.DecryptNew(ciphertext), valuesTest); err != nil {
		panic(err)
	}

	//fmt.Println()
	//fmt.Printf("Level: %d (logQ = %d)\n", ciphertext.Level(), params.LogQLvl(ciphertext.Level()))

	//fmt.Printf("Scale: 2^%f\n", math.Log2(ciphertext.Scale.Float64()))
	fmt.Printf("ValuesTest: %10.14f %10.14f %10.14f %10.14f...\n", valuesTest[0], valuesTest[1], valuesTest[2], valuesTest[3])
	fmt.Printf("ValuesWant: %10.14f %10.14f %10.14f %10.14f...\n", valuesWant[0], valuesWant[1], valuesWant[2], valuesWant[3])

	//precStats := ckks.GetPrecisionStats(params, encoder, nil, valuesWant, valuesTest, 0, false)

	//fmt.Println(precStats.String())
	//fmt.Println()

	return
}
