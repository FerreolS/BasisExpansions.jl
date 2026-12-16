using BasisExpansions
using LinearAlgebra
using Optimisers
using SparseArrays
using Test
using Zygote

using BasisExpansions: get_coefficients, set_coefficients!, polynomial_representation, complex_polynomial_representation
@testset "BasisExpansion" begin
    evaluation_points = 0.0f0:0.5f0:4.0f0
    basis = hcat([evaluation_points .^ n for n in 0:2]...)
    coefs = Float32[0, 0.1, 0.1]
    original = BasisExpansion(basis, coefs)

    #    @test original isa AbstractArray{Float32, 1}
    @test size(original) == size(original())
    @test axes(original) == (axes(basis, 1),)
    @test original[2] ≈ original()[2]
    @test sin.(original) ≈ sin.(original())
    @test collect(original) ≈ original()

    v, re = destructure(original)
    f(x) = sum(abs2, re(x))
    f'(v)

    complex_basis = ComplexF32[1 0; im 1; 2 - im 0.5im]
    complex_coefs = Float32[0.5, -0.25]
    complex_model = BasisExpansion(complex_basis, complex_coefs)
    @test complex_model() ≈ complex_basis * complex_coefs

    for precond in (:column_scaling, :qr)
        model = BasisExpansion(basis, copy(coefs); precond)
        @test model() ≈ original()
        @test get_coefficients(model) ≈ coefs atol = 1.0f-6
        @test set_coefficients!(model, coefs) === model
        @test get_coefficients(model) ≈ coefs atol = 1.0f-6
        @test keys(Optimisers.trainable(model)) == (:coefs,)

        model.coefs .+= Float32[0.2, -0.3, 0.4]
        @test model() ≈ basis * get_coefficients(model) atol = 1.0f-6

        optimizer = Optimisers.Descent(0.1f0)
        state = Optimisers.setup(optimizer, model)
        gradient = (; coefs = ones(Float32, 3))
        _, updated = Optimisers.update(state, model, gradient)
        @test updated.coefs ≈ model.coefs .- 0.1f0
    end

    for T in (Float32, Float64)
        sparse_basis = sparse(T[1 0; 0 2; 1 1])
        sparse_coefs = T[1, 2]
        for precond in (nothing, :column_scaling, :qr)
            model = BasisExpansion(sparse_basis, copy(sparse_coefs); precond)
            @test model() ≈ sparse_basis * sparse_coefs
            @test get_coefficients(model) ≈ sparse_coefs
            if precond !== :qr
                @test model.basis isa SparseMatrixCSC
            end
        end
    end

    # custom preconditioners: unit steps of the trainable coefs are the transform's columns
    for P in (Float32[2, 0.5, 4], Float32[2 1 0; 0 0.5 0; 1 0 4])
        model = BasisExpansion(basis, copy(coefs); precond = P)
        M = P isa AbstractVector ? Diagonal(P) : P
        @test model() ≈ original()
        @test model.coefs ≈ M * coefs
        @test get_coefficients(model) ≈ coefs atol = 1.0f-6
        model.coefs .+= Float32[0.2, -0.3, 0.4]
        @test model() ≈ basis * get_coefficients(model) atol = 1.0f-5
        @test set_coefficients!(model, coefs).coefs ≈ M * coefs
        δ = only(Zygote.gradient(c -> sum(abs2, BasisExpansion(model.basis, c, model.transform)()), model.coefs))
        @test δ ≈ (basis / M)' * (2 .* model())   # gradient in the new coordinates
    end
    @test_throws "one scale per coef" BasisExpansion(basis, coefs; precond = Float32[1, 2])
    @test_throws "finite and nonzero" BasisExpansion(basis, coefs; precond = Float32[1, 0, 2])
    @test_throws "square matrix" BasisExpansion(basis, coefs; precond = ones(Float32, 2, 3))
    @test_throws "finite and invertible" BasisExpansion(basis, coefs; precond = ones(Float32, 3, 3))

    @test polynomial_representation(Float32[2, 3, 4], 1; precond = nothing)() == Float32[2.0, 3.0, 4.0]
    @test polynomial_representation(evaluation_points, 3)() ≈ evaluation_points
    @test_throws ArgumentError BasisExpansion(ones(Float32, 2, 3), coefs; precond = :qr)
    @test_throws ArgumentError BasisExpansion(ones(Float32, 3, 2), Float32[1, 2]; precond = :qr)
    @test_throws ArgumentError BasisExpansion(zeros(Float32, 3, 1), Float32[1]; precond = :column_scaling)
    @test_throws "basis columns must match the number of coefs" BasisExpansion(basis, coefs[1:2])
    @test_throws "basis must have nonempty dimensions" BasisExpansion(zeros(Float32, 0, 1), Float32[1])
    @test_throws "basis and coefs must be finite" BasisExpansion(basis, Float32[0, NaN, 0])

    unconditioned = BasisExpansion(basis, copy(coefs))
    updated_coefs = Float32[0.2, -0.3, 0.4]
    @test set_coefficients!(unconditioned, updated_coefs) === unconditioned
    @test get_coefficients(unconditioned) ≈ updated_coefs

    complex_points = Float32[2, 3, 4]
    shifted_points = complex_points .- minimum(complex_points)
    complex_polynomial = complex_polynomial_representation(complex_points, 1)
    set_coefficients!(complex_polynomial, Float32[0, 1, 0, 0])
    @test complex_polynomial() ≈ complex.(shifted_points, zero.(shifted_points))
    set_coefficients!(complex_polynomial, Float32[0, 0, 0, 1])
    @test complex_polynomial() ≈ complex.(zero.(shifted_points), shifted_points)
end

@testset "BasisExpansion interface and errors" begin
    basis = Float64[1 0; 1 1; 1 2]
    coefs = [1.0, 2.0]
    model = BasisExpansion(basis, coefs)
    values = basis * coefs

    @test ndims(model) == 1
    @test length(model) == 3
    @test size(model, 1) == 3
    @test eltype(model) == Float64

    @test model * 2 ≈ 2 .* values
    @test 2 * model ≈ 2 .* values
    @test model * [2.0 3.0] ≈ values * [2.0 3.0]
    @test ones(2, 3) * model ≈ ones(2, 3) * values
    @test model .* 2 ≈ 2 .* values
    @test model .* model ≈ values .^ 2

    @test_throws "unknown preconditioning" BasisExpansion(basis, coefs; precond = :bogus)

    # all points identical: no shift, constant basis column equal to the point
    @test polynomial_representation([2.0, 2.0, 2.0], 1)() ≈ [2.0, 2.0, 2.0]

    for build in (polynomial_representation, complex_polynomial_representation)
        @test_throws "degree must be positive" build([1.0, 2.0], 0)
        @test_throws "less than or equal" build([1.0, 2.0], 3)
        @test_throws "must be finite" build([1.0, Inf], 1)
    end
end
